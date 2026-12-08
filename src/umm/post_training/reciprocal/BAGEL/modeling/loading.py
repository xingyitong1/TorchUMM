"""Native checkpoint loading with rank-zero materialization for FSDP."""

from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from ..data.data_utils import add_special_tokens
from .autoencoder import load_ae
from .bagel import Bagel, BagelConfig, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from .qwen2 import Qwen2Tokenizer



def build_model(model_path, method, *, materialize=True, dtype=torch.float32, base_weights="ema.safetensors",
                max_latent_size=64, vit_max_side=70, weights_path=None, native_args=None):
    native_args = native_args or {}
    path = Path(model_path)
    tokenizer = Qwen2Tokenizer.from_pretrained(path)
    tokenizer, special_tokens, added = add_special_tokens(tokenizer)
    llm = Qwen2Config.from_json_file(path / "llm_config.json")
    llm.layer_module, llm.qk_norm, llm.freeze_und = native_args.get("layer_module", "Qwen2MoTDecoderLayer"), native_args.get("llm_qk_norm", True), False
    llm.tie_word_embeddings = False
    if added:
        llm.vocab_size = len(tokenizer)
    vit = SiglipVisionConfig.from_json_file(path / "vit_config.json")
    vit.num_hidden_layers += 1 + native_args.get("vit_select_layer", -2)
    vit.rope = native_args.get("vit_rope", False)
    vae, vae_config = load_ae(str(path / "ae.safetensors"))
    vae.requires_grad_(False).eval()
    config = BagelConfig(llm_config=llm, vit_config=vit, vae_config=vae_config,
                         max_latent_size=native_args.get("max_latent_size", max_latent_size),
                         latent_patch_size=native_args.get("latent_patch_size", 2),
                         vit_max_num_patch_per_side=native_args.get("vit_max_num_patch_per_side", vit_max_side),
                         interpolate_pos=native_args.get("interpolate_pos", False),
                         connector_act=native_args.get("connector_act", "gelu_pytorch_tanh"),
                         timestep_shift=native_args.get("timestep_shift", method.timestep_shift))
    with init_empty_weights():
        language = Qwen2ForCausalLM(llm)
        vision = SiglipVisionModel(vit)
        model = Bagel(language, vision, config, method, special_tokens)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit)
    if materialize:
        state = load_file(str(weights_path if weights_path is not None else path / base_weights), device="cpu")
        msg = model.load_state_dict(state, strict=False, assign=True)
        del state
        prefixes = ("semantic_time_embedder.", "semantic_head.", "g2u_predictor.")
        missing = list(msg.missing_keys) if weights_path is not None else [key for key in msg.missing_keys if not key.startswith(prefixes)]
        if missing or msg.unexpected_keys:
            raise RuntimeError(f"Base BAGEL checkpoint mismatch: missing={missing}, unexpected={msg.unexpected_keys}")
        for module in (() if weights_path is not None else (model.semantic_time_embedder, model.semantic_head, model.g2u_predictor)):
            module.to_empty(device="cpu")
            module.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
        if weights_path is None:
            torch.nn.init.zeros_(model.semantic_head.weight)
            torch.nn.init.zeros_(model.semantic_head.bias)
    model.to(dtype=dtype)
    return model, vae, tokenizer
