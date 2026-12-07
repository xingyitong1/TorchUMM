"""Reuse BAGEL weights and layers; add joint semantic flow and a G2U head."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .native import add_bagel_path

add_bagel_path()
from modeling.bagel import Bagel
from modeling.bagel.modeling_utils import TimestepEmbedder

from ..attention import block_causal_rule, packed_attention_mask
from ..flow import JointSchedule, corrupt
from ..predictor import MaskedPredictor, resize_teacher, visible_patch_indexes
from .packing import SequenceBuilder


class ReciprocalBagel(Bagel):
    def __init__(self, language_model, vit_model, config, method, special_tokens):
        super().__init__(language_model, vit_model, config)
        if config.llm_config.layer_module != "Qwen2MoTDecoderLayer":
            raise ValueError("The BAGEL implementation requires Qwen2MoTDecoderLayer")
        if config.llm_config.freeze_und:
            raise ValueError("freeze_und must be False: VQA and G2U train the understanding path")
        if max(method.target_layers) >= len(language_model.model.layers):
            raise ValueError("A target layer is outside the BAGEL backbone")
        self.method = method
        self.special_tokens = special_tokens
        self.schedule = JointSchedule(method.semantic_offset, method.timestep_shift)
        self.semantic_time_embedder = TimestepEmbedder(self.hidden_size)
        self.semantic_head = nn.Linear(self.hidden_size, self.hidden_size)
        nn.init.zeros_(self.semantic_head.weight)
        nn.init.zeros_(self.semantic_head.bias)
        self.g2u_predictor = MaskedPredictor(
            self.hidden_size, self.hidden_size * len(method.target_layers),
            width=method.predictor_width, depth=method.predictor_depth, heads=method.predictor_heads,
        )

    def encode_visual(self, patches, positions, *, freeze=False):
        lengths = [len(x) for x in patches]
        device = patches[0].device
        cu = F.pad(torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(0), (1, 0)).int()
        # Branch-local stop-gradient: never change requires_grad or freeze flags
        # between forwards (FSDP and activation recomputation must see stable state).
        with torch.no_grad() if freeze else nullcontext():
            h = self.vit_model(
                packed_pixel_values=torch.cat(patches),
                packed_flattened_position_ids=torch.cat(positions),
                cu_seqlens=cu, max_seqlen=max(lengths),
            )
            h = self.connector(h)
        return list(h.split(lengths))

    def backbone(self, packed, *, capture_indexes=None, source_grids=None, target_grids=None):
        x = packed["packed_sequence"]
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        lengths, splits, modes = packed["sample_lens"], packed["split_lens"], packed["modes"]
        if self.method.attention_backend == "flex":
            # BAGEL's attention pads Q/K/V to sum(sample_lens) internally. Keep
            # its tile-aligned contract; the padding is an isolated document.
            padding = (-len(x)) % 128
            if padding:
                lengths, splits, modes = lengths + [padding], splits + [padding], modes + ["causal"]
            mask = packed_attention_mask(lengths, splits, modes, device=x.device)
        else:
            rule = block_causal_rule(lengths, splits, modes, device=x.device)
            ix = torch.arange(len(x), device=x.device)
            allowed = rule(0, 0, ix[:, None], ix[None, :])
            dense = torch.zeros_like(allowed, dtype=x.dtype).masked_fill(~allowed, -torch.inf)
            mask, start = [], 0
            for n in lengths:
                # BAGEL selects memory-efficient SDPA, which requires an
                # aligned bias row stride even for ragged sample lengths.
                per_sample = dense[start:start + n, start:start + n].contiguous()
                mask.append(F.pad(per_sample, (0, (-n) % 8))[:, :n])
                start += n
        lm = self.language_model.model
        cos, sin = lm.rotary_emb(x, packed["packed_position_ids"][None])
        und, gen = packed["packed_und_token_indexes"], packed["packed_gen_token_indexes"]
        targets = {}
        for i, layer in enumerate(lm.layers):
            x = layer(
                packed_sequence=x, sample_lens=lengths, attention_mask=mask,
                packed_position_embeddings=(cos.squeeze(0), sin.squeeze(0)),
                packed_und_token_indexes=und, packed_gen_token_indexes=gen,
            )
            if capture_indexes is not None and i in self.method.target_layers:
                targets[i] = [resize_teacher(x[indexes], src, dst)
                              for indexes, src, dst in zip(capture_indexes, source_grids, target_grids)]
        output = torch.empty_like(x)
        output[und] = lm.norm(x[und])
        output[gen] = lm.norm_moe_gen(x[gen])
        if capture_indexes is None:
            return output, None
        targets = [torch.cat([targets[layer][j] for layer in self.method.target_layers], -1)
                   for j in range(len(capture_indexes))]
        return output, targets

    def joint_velocity(self, batch, semantic, image, semantic_times, image_times, *, capture=False):
        device = semantic[0].device
        builder = SequenceBuilder(device, self.special_tokens)
        embed = self.language_model.model.embed_tokens
        sem_indexes, image_indexes = [], []
        # One call per module per rank, independent of each rank's image count.
        st = self.semantic_time_embedder(semantic_times)
        zt = self.time_embedder(image_times)
        sem_pos = self.vit_pos_embed(torch.cat(batch["vit_positions"])).split([len(x) for x in semantic])
        image_pos = self.latent_pos_embed(torch.cat(batch["latent_positions"])).split([len(x) for x in image])
        image_input = self.vae2llm(torch.cat(image)).split([len(x) for x in image])
        for j, (s, z, caption) in enumerate(zip(semantic, image_input, batch["captions"])):
            builder.text(caption, embed)
            sem_indexes.append(builder.image(s + st[j] + sem_pos[j], embed, generation=True))
            image_indexes.append(builder.image(z + zt[j] + image_pos[j], embed, generation=True))
            builder.end_sample()
        hidden, targets = self.backbone(
            builder.finish(), capture_indexes=image_indexes if capture else None,
            source_grids=batch["latent_grids"], target_grids=batch["vit_grids"],
        )
        vs = self.semantic_head(hidden[torch.cat(sem_indexes)]).split([len(x) for x in semantic])
        vz = self.llm2vae(hidden[torch.cat(image_indexes)]).split([len(x) for x in image])
        return vs, vz, targets

    def generation_loss(self, batch):
        clean = self.encode_visual(batch["vit_patches"], batch["vit_positions"], freeze=self.method.freeze_generation_encoder)
        ts, tz = self.schedule.sample(len(clean), device=clean[0].device, distribution=self.method.time_distribution)
        sem_pairs = [corrupt(x, t) for x, t in zip(clean, ts)]
        image_pairs = [corrupt(x, t) for x, t in zip(batch["latents"], tz)]
        vs, vz, targets = self.joint_velocity(
            batch, [p[0] for p in sem_pairs], [p[0] for p in image_pairs], ts, tz,
            capture=self.method.g2u_loss_weight > 0,
        )
        def velocity_loss(predictions, pairs):
            # Detach the regression target even when encoder training is ablated on.
            error = (torch.cat(predictions).float() - torch.cat([p[1] for p in pairs]).detach().float()).square().mean(-1)
            return error.sum(), error.numel()
        times = torch.stack([ts, tz], -1) if self.method.semantic_offset else tz
        return {"semantic": velocity_loss(vs, sem_pairs), "image": velocity_loss(vz, image_pairs)}, {"targets": targets, "times": times.detach()}

    def g2u_loss(self, batch, teacher):
        keep = [visible_patch_indexes(len(x), self.method.mask_ratio, x.device) for x in batch["vit_patches"]]
        patches = [x[k] for x, k in zip(batch["vit_patches"], keep)]
        positions = [x[k] for x, k in zip(batch["vit_positions"], keep)]
        visible = self.encode_visual(patches, positions)
        pos = self.vit_pos_embed(torch.cat(positions)).split([len(x) for x in visible])
        builder = SequenceBuilder(visible[0].device, self.special_tokens)
        indexes = []
        for x, p in zip(visible, pos):
            indexes.append(builder.image(x + p, self.language_model.model.embed_tokens, generation=False))
            builder.end_sample()
        h, _ = self.backbone(builder.finish())
        predictions, masked = self.g2u_predictor(
            [h[i] for i in indexes], keep, batch["vit_grids"], teacher["times"],
            backend=self.method.attention_backend,
        )
        target = torch.cat(teacher["targets"])[masked].detach()
        error = F.smooth_l1_loss(predictions.float(), target.float(), reduction="none", beta=1).mean(-1)
        return {"g2u": (error.sum(), error.numel())}, None

    def understanding_loss(self, batch):
        visible = self.encode_visual(batch["vit_patches"], batch["vit_positions"])
        pos = self.vit_pos_embed(torch.cat(batch["vit_positions"])).split([len(x) for x in visible])
        builder = SequenceBuilder(visible[0].device, self.special_tokens)
        embed = self.language_model.model.embed_tokens
        cursor = 0
        for count, turns in zip(batch["image_counts"], batch["turns"]):
            for _ in range(count):
                builder.image(visible[cursor] + pos[cursor], embed, generation=False)
                cursor += 1
            for ids, supervise in turns:
                builder.text(ids, embed, supervise=supervise)
            builder.end_sample()
        packed = builder.finish()
        h, _ = self.backbone(packed)
        logits = self.language_model.lm_head(h[packed["ce_indexes"]])
        loss = F.cross_entropy(logits.float(), packed["labels"], reduction="sum")
        return {"ce": (loss, len(packed["labels"]))}, None

    def forward(self, task, batch, teacher=None):
        if task == "generation":
            return self.generation_loss(batch)
        if task == "g2u":
            return self.g2u_loss(batch, teacher)
        if task == "understanding":
            return self.understanding_loss(batch)
        if task == "velocity":
            return self.joint_velocity(batch, **teacher)
        raise ValueError(f"Unknown reciprocal task: {task}")
