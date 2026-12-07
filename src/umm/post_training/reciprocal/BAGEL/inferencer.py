# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""BAGEL joint denoising and complete-image VQA inference."""

import json
import os
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from PIL import Image

from ..config import MethodConfig
from ..flow import JointSchedule, sample_joint
from .modeling.loading import build_model
from .data.dataset_base import image_tensor, position_ids


VLM_THINK_SYSTEM_PROMPT = '''You should first think about the reasoning process in the mind and then provide the user with the answer. 
The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> answer here'''


@torch.no_grad()
def generate(model, vae, tokenizer, prompt, *, height=512, width=512, vit_edge=448,
             steps=50, cfg_scale=4.0, solver="euler", seed=42, timestep_shift=None):
    device = next(model.parameters()).device
    stride = model.latent_downsample
    if height % stride or width % stride or min(height, width) < stride:
        raise ValueError(f"Image dimensions must be positive multiples of {stride}")
    zg = height // stride, width // stride
    sg = tuple(max(1, round(n / max(height, width) * vit_edge / model.vit_patch_size)) for n in (height, width))
    generator = torch.Generator(device=device).manual_seed(seed)
    semantic = torch.randn(sg[0] * sg[1], model.hidden_size, generator=generator, device=device)
    latent = torch.randn(zg[0] * zg[1], model.patch_latent_dim, generator=generator, device=device)
    captions = [tokenizer.encode(prompt, add_special_tokens=False)]
    if cfg_scale != 1:
        captions.append([])
    count = len(captions)
    batch = dict(captions=captions, vit_grids=[sg] * count, latent_grids=[zg] * count,
                 vit_positions=[position_ids(sg, model.vit_max_num_patch_per_side).to(device)] * count,
                 latent_positions=[position_ids(zg, model.max_latent_size).to(device)] * count)

    def velocity(s, z, ts, tz):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vs, vz, _ = model.joint_velocity(batch, [s] * count, [z] * count, ts.expand(count), tz.expand(count))
        if count == 1:
            return vs[0].float(), vz[0].float()
        return (vs[1].float() + cfg_scale * (vs[0].float() - vs[1].float()),
                vz[1].float() + cfg_scale * (vz[0].float() - vz[1].float()))

    shift = model.method.timestep_shift if timestep_shift is None else timestep_shift
    schedule = JointSchedule(model.method.semantic_offset, shift)
    _, latent = sample_joint(velocity, semantic, latent, schedule, steps=steps, solver=solver)
    p, c = model.latent_patch_size, model.latent_channel
    latent = latent.reshape(*zg, p, p, c).permute(4, 0, 2, 1, 3).reshape(1, c, zg[0] * p, zg[1] * p)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pixels = vae.decode(latent)
    array = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array)


class InterleaveInferencer:
    name = "bagel_reciprocal"

    def load(self, cfg):
        checkpoint = Path(cfg["checkpoint_path"])
        if not (checkpoint / "complete.json").exists():
            raise ValueError(f"Checkpoint is not complete: {checkpoint}")
        saved = json.loads((checkpoint / "config.json").read_text())
        method = MethodConfig(**saved.get("method", {}))
        self.model, self.vae, self.tokenizer = build_model(cfg.get("model_path", saved["model_path"]), method, dtype=torch.bfloat16)
        state = {"model": self.model.state_dict()}
        # Evaluation workers may own independent process groups; each loads a
        # complete inference model without cross-worker collectives.
        dcp.load_state_dict(state, storage_reader=dcp.FileSystemReader(checkpoint / "shards"), no_dist=True)
        self.model.load_state_dict(state["model"], strict=True)
        del state
        self.device = torch.device(cfg.get("device", f"cuda:{os.environ.get('LOCAL_RANK', 0)}"))
        torch.cuda.set_device(self.device)
        self.model.to(self.device).eval()
        self.vae.to(self.device).eval()
        self.vit_edge = saved.get("data", {}).get("vit_edge", 448)
        self.seed = cfg.get("seed", 42)
        self.sample_index = 0
        self.defaults = cfg.get("generation_cfg", {})
        self.understanding_defaults = cfg.get("understanding_cfg", {})

    def generation(self, prompt, output_path=None, generation_cfg=None):
        cfg = {**self.defaults, **(generation_cfg or {})}
        seed = cfg.get("seed", self.seed + self.sample_index)
        self.sample_index += 1
        height, width = cfg.get("image_shapes", (cfg.get("height", 512), cfg.get("width", 512)))
        image = generate(self.model, self.vae, self.tokenizer, prompt, height=height, width=width,
                         vit_edge=self.vit_edge, steps=cfg.get("num_timesteps", 50),
                         cfg_scale=cfg.get("cfg_text_scale", 4.0), solver=cfg.get("solver", "euler"),
                         seed=seed, timestep_shift=cfg.get("timestep_shift"))
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
        return {"image": image}

    def understanding(self, prompt=None, images=None, videos=None, understanding_cfg=None):
        options = {**self.understanding_defaults, **(understanding_cfg or {})}
        if videos:
            raise NotImplementedError("The reciprocal adapter currently handles image understanding")
        image_list = []
        for path in images or []:
            with Image.open(path) as image:
                image_list.append(image.convert("RGB"))
        if options.get("think", False):
            prompt = VLM_THINK_SYSTEM_PROMPT + "\n" + (prompt or "")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text = self.model.chat(
                self.tokenizer, self.model.special_tokens,
                lambda image: image_tensor(image, self.vit_edge, self.model.vit_patch_size),
                image_list, prompt or "", max_length=options.get("max_think_token_n", 1000),
                do_sample=options.get("do_sample", False), temperature=options.get("text_temperature", 0.3),
            )
        return {"text": text}

    def editing(self, **kwargs):
        raise NotImplementedError("Reciprocal training defines text-to-image generation and VQA; editing needs an explicit conditioning recipe")
