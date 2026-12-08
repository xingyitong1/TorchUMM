# Copyright (c) 2023-2024 DeepSeek.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

from attrdict import AttrDict
from einops import rearrange
import torch
from transformers.configuration_utils import PretrainedConfig
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    PreTrainedModel,
    LlamaConfig,
    LlamaForCausalLM,
)
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from janus.janusflow.models.clip_encoder import CLIPVisionTower
from janus.janusflow.models.uvit import ShallowUViTEncoder, ShallowUViTDecoder
import torch.nn as nn
import torch.nn.functional as F


def model_name_to_cls(cls_name):

    if "CLIPVisionTower" in cls_name:
        cls = CLIPVisionTower
    elif "ShallowUViTEncoder" in cls_name:
        cls = ShallowUViTEncoder
    elif "ShallowUViTDecoder" in cls_name:
        cls = ShallowUViTDecoder
    else:
        raise ValueError(f"class_name {cls_name} is invalid.")

    return cls


class VisionUnderstandEncoderConfig(PretrainedConfig):
    model_type = "vision_und_enc"
    cls: str = ""
    params: AttrDict = {}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class VisionGenerationEncoderConfig(PretrainedConfig):
    model_type = "vision_gen_enc"
    cls: str = ""
    params: AttrDict = {}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class VisionGenerationDecoderConfig(PretrainedConfig):
    model_type = "vision_gen_dec"
    cls: str = ""
    params: AttrDict = {}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class MultiModalityConfig(PretrainedConfig):
    model_type = "multi_modality"
    vision_und_enc_config: VisionUnderstandEncoderConfig
    language_config: LlamaConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        vision_und_enc_config = kwargs.get("vision_und_enc_config", {})
        self.vision_und_enc_config = VisionUnderstandEncoderConfig(
            **vision_und_enc_config
        )

        vision_gen_enc_config = kwargs.get("vision_gen_enc_config", {})
        self.vision_gen_enc_config = VisionGenerationEncoderConfig(
            **vision_gen_enc_config
        )

        vision_gen_dec_config = kwargs.get("vision_gen_dec_config", {})
        self.vision_gen_dec_config = VisionGenerationDecoderConfig(
            **vision_gen_dec_config
        )

        language_config = kwargs.get("language_config", {})
        if isinstance(language_config, LlamaConfig):
            self.language_config = language_config
        else:
            self.language_config = LlamaConfig(**language_config)


class MultiModalityPreTrainedModel(PreTrainedModel):
    config_class = MultiModalityConfig
    base_model_prefix = "multi_modality"
    _no_split_modules = []
    _skip_keys_device_placement = "past_key_values"


class MultiModalityCausalLM(MultiModalityPreTrainedModel):

    def __init__(self, config: MultiModalityConfig):
        super().__init__(config)
        hidden_size = config.language_config.hidden_size
        vision_width = config.vision_und_enc_config.params.get("width", 1024)
        generation_width = config.vision_gen_enc_config.params.get("block_out_channels", [768])[-1]

        # vision understanding encoder
        vision_und_enc_config = config.vision_und_enc_config
        vision_und_enc_cls = model_name_to_cls(vision_und_enc_config.cls)
        self.vision_und_enc_model = vision_und_enc_cls(**vision_und_enc_config.params)

        # vision understanding aligner
        self.vision_und_enc_aligner = nn.Linear(vision_width, hidden_size, bias=True)

        # begin of understanding embedding
        self.beg_of_und_embed = nn.Parameter(torch.zeros(1, hidden_size))

        # vision generation encoder
        vision_gen_enc_config = config.vision_gen_enc_config
        vision_gen_enc_cls = model_name_to_cls(vision_gen_enc_config.cls)
        self.vision_gen_enc_model = vision_gen_enc_cls(**vision_gen_enc_config.params)

        # vision generation encoder aligner
        self.vision_gen_enc_aligner = nn.Linear(generation_width, hidden_size, bias=True)

        # vision generation decoder
        vision_gen_dec_config = config.vision_gen_dec_config
        vision_gen_dec_cls = model_name_to_cls(vision_gen_dec_config.cls)
        self.vision_gen_dec_model = vision_gen_dec_cls(**vision_gen_dec_config.params)

        # language model
        language_config = config.language_config
        self.language_model = LlamaForCausalLM(language_config)

        # vision generation decoder aligner
        self.vision_gen_dec_aligner_norm = LlamaRMSNorm(
            hidden_size, eps=language_config.rms_norm_eps
        )
        self.vision_gen_dec_aligner = nn.Linear(hidden_size, generation_width, bias=True)
        # The released inference checkpoint does not contain the training-only head.
        self.repa_head = None
        if getattr(config, "repa_layer", 0):
            self.enable_repa(config.repa_layer)

    def enable_repa(self, layer=6):
        """Align after the 6th decoder block (one-based), as in the paper."""
        if not 1 <= layer < self.config.language_config.num_hidden_layers:
            raise ValueError("repa_layer must be an intermediate block index (one-based).")
        self.config.repa_layer = layer
        if self.repa_head is None:
            width = self.config.language_config.hidden_size
            self.repa_head = nn.Sequential(
                nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
                nn.SiLU(), nn.Linear(width, self.vision_und_enc_aligner.in_features),
            )

    def predict_velocity(self, input_ids, attention_mask, noisy_latents, timesteps,
                         return_repa=False):
        """Native causal JanusFlow forward; t=0 is noise, t=1 is clean.

        input_ids excludes the final generation marker, replaced by t_emb.
        Position IDs deliberately include left padding/CFG holes, matching the
        released inference implementation (which passes no position_ids).
        """
        z, t_emb, skips = self.vision_gen_enc_model(noisy_latents, timesteps * 1000.0)
        batch, channels, height, width = z.shape
        z = self.vision_gen_enc_aligner(z.flatten(2).transpose(1, 2))
        text = self.language_model.get_input_embeddings()(input_ids)
        embeds = torch.cat([text, t_emb[:, None], z], dim=1)
        mask = torch.cat([attention_mask, attention_mask.new_ones((batch, z.shape[1] + 1))], dim=1)
        outputs = self.language_model.model(
            inputs_embeds=embeds, attention_mask=mask, use_cache=False,
            output_hidden_states=return_repa, return_dict=True,
        )
        hidden = outputs.last_hidden_state[:, -height * width:]
        hidden = self.vision_gen_dec_aligner(self.vision_gen_dec_aligner_norm(hidden))
        hidden = hidden.transpose(1, 2).reshape(batch, channels, height, width)
        velocity = self.vision_gen_dec_model(hidden, list(skips), t_emb)
        features = None
        if return_repa:
            features = self.repa_head(outputs.hidden_states[self.config.repa_layer][:, -height * width:])
        return velocity, features

    def forward(self, task, input_ids, attention_mask, **kwargs):
        """All trainable work goes through forward so DDP observes each branch."""
        if task == "generation":
            clean = kwargs["latents"].detach().float()
            noise = kwargs.get("noise")
            noise = torch.randn_like(clean) if noise is None else noise.float()
            t = kwargs["timesteps"].float()
            noisy = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * clean
            repa = kwargs.get("repa_pixel_values") is not None
            velocity, features = self.predict_velocity(
                input_ids, attention_mask, noisy.to(kwargs["latents"].dtype), t, repa,
            )
            flow_sum = (velocity.float() - (clean - noise)).square().flatten(1).mean(1).sum()
            repa_sum = flow_sum.new_zeros(())
            if repa:
                with torch.no_grad():
                    target = self.vision_und_enc_model(kwargs["repa_pixel_values"])
                if target.shape != features.shape:
                    raise ValueError(f"REPA grids must match: {target.shape} != {features.shape}")
                repa_sum = -F.cosine_similarity(features.float(), target.float(), dim=-1).mean(1).sum()
            return {"flow_sum": flow_sum, "repa_sum": repa_sum}
        if task == "understanding":
            embeds = self.prepare_inputs_embeds(
                input_ids=input_ids, pixel_values=kwargs["pixel_values"],
                images_seq_mask=kwargs["images_seq_mask"], images_emb_mask=kwargs["images_emb_mask"],
            )
            hidden = self.language_model.model(
                inputs_embeds=embeds, attention_mask=attention_mask, use_cache=False,
                return_dict=True,
            ).last_hidden_state
            labels = kwargs["labels"][:, 1:]
            valid = labels != -100
            # Avoid allocating [batch, sequence, 102400] logits for masked prompts.
            logits = self.language_model.lm_head(hidden[:, :-1][valid])
            ce_sum = F.cross_entropy(logits.float(), labels[valid], reduction="sum")
            return {"ce_sum": ce_sum}
        raise ValueError(f"Unknown JanusFlow SFT task: {task}")

    def prepare_inputs_embeds(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        images_seq_mask: torch.LongTensor,
        images_emb_mask: torch.LongTensor,
        **kwargs,
    ):
        """

        Args:
            input_ids (torch.LongTensor): [b, T]
            pixel_values (torch.FloatTensor):   [b, n_images, 3, h, w]
            images_seq_mask (torch.BoolTensor): [b, T]
            images_emb_mask (torch.BoolTensor): [b, n_images, n_image_tokens]

            assert torch.sum(images_seq_mask) == torch.sum(images_emb_mask)

        Returns:
            input_embeds (torch.Tensor): [b, T, D]
        """

        if not images_seq_mask.any():
            return self.language_model.get_input_embeddings()(input_ids.clamp_min(0))
        bs, n = pixel_values.shape[0:2]
        images = rearrange(pixel_values, "b n c h w -> (b n) c h w")
        # [b x n, T2, D]
        images_embeds = self.vision_und_enc_model(images)
        images_embeds = self.vision_und_enc_aligner(images_embeds)
        # print(images_embeds.shape, self.beg_of_und_embed.shape, images_seq_mask.shape, input_ids.shape)
        beg_of_und_embed = self.beg_of_und_embed[0]
        images_embeds = torch.cat(
            [
                beg_of_und_embed.view(1, 1, -1).repeat(images_embeds.shape[0], 1, 1),
                images_embeds,
            ],
            dim=1,
        )
        # [b x n, T2, D] -> [b, n x T2, D]
        images_embeds = rearrange(images_embeds, "(b n) t d -> b (n t) d", b=bs, n=n)
        # [b, n, T2] -> [b, n x T2]
        images_emb_mask = rearrange(images_emb_mask, "b n t -> b (n t)")

        # [b, T, D]
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids.clamp_min(0))

        # replace with the image embeddings
        inputs_embeds[images_seq_mask] = images_embeds[images_emb_mask]

        return inputs_embeds


AutoConfig.register("vision_und_enc", VisionUnderstandEncoderConfig)
AutoConfig.register("vision_gen_enc", VisionGenerationEncoderConfig)
AutoConfig.register("vision_gen_dec", VisionGenerationDecoderConfig)
AutoConfig.register("multi_modality", MultiModalityConfig)
AutoModelForCausalLM.register(MultiModalityConfig, MultiModalityCausalLM)
