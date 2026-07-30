"""Joint OmniGen2 SFT for image generation/editing and visual understanding.

Generation rows follow the official OmniGen2 JSONL schema. Visual
understanding rows follow the LLaVA conversation schema. The two objectives
share one optimizer but run in homogeneous batches, avoiding ambiguous mixed
losses and matching distributed collectives on every rank.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKL
from diffusers.optimization import get_scheduler
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from umm.core.config import load_config
from umm.post_training.sft.omnigen2.dataset import (
    OmniGen2JointCollator,
    OmniGen2JointDataset,
    TaskBatchSampler,
)


def _train_config(path: str) -> dict[str, Any]:
    raw = load_config(path)
    config = raw.get("train", raw)
    if not isinstance(config, dict):
        raise ValueError("The training config must contain a `train` mapping.")
    return config


def _path(value: str | Path) -> str:
    return str(Path(value).expanduser().resolve())


def _add_omnigen2_root(root: str) -> None:
    path = _path(root)
    if path not in sys.path:
        sys.path.insert(0, path)


def _latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = sorted(
        (path for path in output_dir.glob("checkpoint-*") if path.is_dir()),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    return checkpoints[-1] if checkpoints else None


def _is_fsdp(accelerator: Accelerator) -> bool:
    distributed_type = getattr(accelerator.state, "distributed_type", None)
    return bool(distributed_type and str(distributed_type).upper().endswith("FSDP"))


def _prepare_models(
    accelerator: Accelerator,
    transformer: torch.nn.Module,
    mllm: torch.nn.Module | None,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> tuple[torch.nn.Module, torch.nn.Module | None, torch.optim.Optimizer, Any]:
    """Prepare DiT and Qwen independently because they need different FSDP wraps."""
    # OmniGen2's official LoRA recipe freezes Qwen. DDP/FSDP rejects a module
    # with no trainable parameters, so the frozen model remains local inference-only.
    if mllm is None:
        transformer, optimizer, scheduler = accelerator.prepare(transformer, optimizer, scheduler)
        return transformer, None, optimizer, scheduler
    if not _is_fsdp(accelerator):
        transformer = accelerator.prepare(transformer)
        mllm = accelerator.prepare(mllm)
        optimizer, scheduler = accelerator.prepare(optimizer, scheduler)
        return transformer, mllm, optimizer, scheduler

    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    plugin = accelerator.state.fsdp_plugin

    def prepare_model(model: torch.nn.Module, classes: list[str]) -> torch.nn.Module:
        plugin.transformer_cls_names_to_wrap = classes
        plugin.auto_wrap_policy = transformer_auto_wrap_policy
        return accelerator.prepare(model)

    transformer = prepare_model(transformer, ["OmniGen2TransformerBlock"])
    mllm = prepare_model(mllm, ["Qwen2_5_VLDecoderLayer", "Qwen2_5_VLVisionBlock"])
    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)
    return transformer, mllm, optimizer, scheduler


def _encode_latent(vae: Any, image: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    latent = vae.encode(image.unsqueeze(0).to(device=vae.device, dtype=vae.dtype)).latent_dist.sample()
    if vae.config.shift_factor is not None:
        latent = latent - vae.config.shift_factor
    if vae.config.scaling_factor is not None:
        latent = latent * vae.config.scaling_factor
    return latent.squeeze(0).to(dtype=dtype)


def _export_artifact(
    accelerator: Accelerator,
    transformer: torch.nn.Module,
    mllm: torch.nn.Module | None,
    processor: Any,
    output_dir: Path,
    step: int,
    config: dict[str, Any],
) -> None:
    """Save updated components in TorchUMM's inference-overlay layout."""
    accelerator.wait_for_everyone()
    use_lora = bool(config.get("optimization", {}).get("lora", False))
    transformer_state = accelerator.get_state_dict(transformer)
    # A transformer-only LoRA artifact does not need, and should not gather,
    # the frozen MLLM's full state.
    mllm_state = None if use_lora else accelerator.get_state_dict(mllm)
    if not accelerator.is_main_process:
        return

    artifact = output_dir / "exports" / f"step-{step}"
    transformer_dir = artifact / "transformer"
    text_encoder_dir = artifact / "text_encoder"
    transformer_dir.mkdir(parents=True, exist_ok=True)
    if use_lora:
        from peft.utils import get_peft_model_state_dict
        from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline

        lora_state = get_peft_model_state_dict(
            accelerator.unwrap_model(transformer), state_dict=transformer_state
        )
        OmniGen2Pipeline.save_lora_weights(
            save_directory=transformer_dir, transformer_lora_layers=lora_state
        )
    else:
        if mllm is None or mllm_state is None:
            raise RuntimeError("Full OmniGen2 SFT export requires a trainable MLLM.")
        text_encoder_dir.mkdir(parents=True, exist_ok=True)
        accelerator.unwrap_model(transformer).save_pretrained(
            transformer_dir, state_dict=transformer_state, safe_serialization=True
        )
        accelerator.unwrap_model(mllm).save_pretrained(
            text_encoder_dir, state_dict=mllm_state, safe_serialization=True
        )
        processor.save_pretrained(text_encoder_dir)
    (artifact / "manifest.json").write_text(
        json.dumps(
            {
                "format": "torchumm-omnigen2-component-overlay-v1",
                "base_model_path": config["model"]["model_path"],
                "step": step,
                "transformer_lora_path" if use_lora else "transformer_path": "transformer",
                "text_encoder_path": None if use_lora else "text_encoder",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[omnigen2-sft] exported inference artifact: {artifact}", flush=True)


def run(config_path: str) -> None:
    cfg = _train_config(config_path)
    required = ("omnigen2_root", "model", "data", "output_dir")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"OmniGen2 SFT config is missing: {', '.join(missing)}")
    _add_omnigen2_root(str(cfg["omnigen2_root"]))

    from omnigen2.models.transformers.repo import OmniGen2RotaryPosEmbed
    from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel
    from omnigen2.transport import create_transport

    train_cfg = cfg.get("optimization", {}) or {}
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    output_dir = Path(_path(cfg["output_dir"]))
    accelerator = Accelerator(
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 1)),
        mixed_precision=str(train_cfg.get("mixed_precision", "bf16")),
        project_config=ProjectConfiguration(project_dir=str(output_dir), logging_dir=str(output_dir / "logs")),
    )
    if cfg.get("seed") is not None:
        set_seed(int(cfg["seed"]), device_specific=True)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "no": torch.float32,
    }.get(accelerator.mixed_precision, torch.float32)
    base_model_path = _path(model_cfg["model_path"])
    mllm_path = _path(model_cfg.get("mllm_path", str(Path(base_model_path) / "mllm")))
    processor_path = _path(model_cfg.get("processor_path", str(Path(base_model_path) / "mllm_processor")))
    vae_path = _path(model_cfg["vae_path"])
    vae_subfolder = model_cfg.get("vae_subfolder")

    transformer = OmniGen2Transformer2DModel.from_pretrained(
        base_model_path, subfolder="transformer", torch_dtype=dtype
    )
    mllm = Qwen2_5_VLForConditionalGeneration.from_pretrained(mllm_path, torch_dtype=dtype)
    processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"
    vae = AutoencoderKL.from_pretrained(vae_path, subfolder=vae_subfolder).to(
        accelerator.device, dtype=dtype
    )
    vae.requires_grad_(False)
    vae.eval()

    use_lora = bool(train_cfg.get("lora", False))
    if use_lora:
        from peft import LoraConfig

        transformer.requires_grad_(False)
        transformer.add_adapter(
            LoraConfig(
                r=int(train_cfg.get("lora_rank", 8)),
                lora_alpha=int(train_cfg.get("lora_alpha", train_cfg.get("lora_rank", 8))),
                lora_dropout=float(train_cfg.get("lora_dropout", 0.0)),
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
                init_lora_weights="gaussian",
            )
        )
        # The official recipe trains only the diffusion transformer.
        mllm.requires_grad_(False)
        if any(source.get("_kind") == "vqa" for source in _source_kinds(data_cfg["config_path"])):
            raise ValueError("Official OmniGen2 LoRA only supports generation data; remove VQA sources or use full SFT.")
        mllm.eval().to(accelerator.device)
    else:
        transformer.requires_grad_(True)
        mllm.requires_grad_(True)
        transformer.train()
        mllm.train()

    if bool(train_cfg.get("gradient_checkpointing", True)):
        transformer.enable_gradient_checkpointing()
        if not use_lora:
            mllm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    dataset = OmniGen2JointDataset(
        data_cfg["config_path"],
        tokenizer,
        processor,
        data_cfg.get("max_input_pixels"),
        data_cfg.get("max_output_pixels"),
        data_cfg.get("max_side_length"),
    )
    sampler = TaskBatchSampler(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 1)),
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
        seed=int(cfg.get("seed", 42)),
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=OmniGen2JointCollator(tokenizer, int(data_cfg.get("max_text_tokens", 888))),
    )
    if len(dataloader) == 0:
        raise ValueError("No full homogeneous batches are available; reduce batch_size or add data.")

    params = [
        parameter
        for parameter in list(transformer.parameters()) + list(mllm.parameters())
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(train_cfg.get("learning_rate", 8e-7)),
        betas=tuple(train_cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        eps=float(train_cfg.get("adam_epsilon", 1e-8)),
    )
    max_steps = int(train_cfg.get("max_steps", 1000))
    scheduler = get_scheduler(
        str(train_cfg.get("lr_scheduler", "constant_with_warmup")),
        optimizer,
        num_warmup_steps=int(train_cfg.get("warmup_steps", 0)),
        num_training_steps=max_steps,
    )
    transformer, prepared_mllm, optimizer, scheduler = _prepare_models(
        accelerator, transformer, None if use_lora else mllm, optimizer, scheduler
    )
    if prepared_mllm is not None:
        mllm = prepared_mllm

    transport_cfg = cfg.get("transport", {}) or {}
    transport_cfg.setdefault(
        "seq_len", int(data_cfg.get("max_output_pixels", 1024 * 1024)) // 16 // 16
    )
    transport = create_transport(**transport_cfg)
    freqs_cis = OmniGen2RotaryPosEmbed.get_freqs_cis(
        accelerator.unwrap_model(transformer).config.axes_dim_rope,
        accelerator.unwrap_model(transformer).config.axes_lens,
        theta=10000,
    )
    resume = str(train_cfg.get("resume_from", ""))
    if resume == "latest":
        latest = _latest_checkpoint(output_dir)
        resume = str(latest) if latest else ""
    step = 0
    if resume:
        accelerator.load_state(resume)
        step = int(Path(resume).name.split("-")[-1])
        accelerator.print(f"Resumed OmniGen2 SFT from {resume}")

    checkpoint_every = int(train_cfg.get("checkpoint_every", 500))
    export_every = int(train_cfg.get("export_every", checkpoint_every))
    epochs = math.ceil(max_steps / max(len(dataloader), 1))
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for batch in dataloader:
            if step >= max_steps:
                break
            with accelerator.accumulate(transformer, *(() if use_lora else (mllm,))):
                if batch["task"] == "vqa":
                    loss = _vqa_loss(mllm, batch, accelerator.device)
                else:
                    loss = _generation_loss(
                        transformer,
                        mllm,
                        vae,
                        transport,
                        freqs_cis,
                        batch,
                        accelerator,
                        dtype,
                        train_mllm=not use_lora,
                    )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params, float(train_cfg.get("max_grad_norm", 1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                step += 1
                accelerator.log(
                    {
                        "loss": loss.detach().float().item(),
                        "lr": scheduler.get_last_lr()[0],
                        "task": batch["task"],
                    },
                    step=step,
                )
                if accelerator.is_main_process:
                    print(
                        f"[omnigen2-sft] step={step} task={batch['task']} "
                        f"loss={loss.detach().float().item():.5f}",
                        flush=True,
                    )
                if checkpoint_every and step % checkpoint_every == 0:
                    accelerator.save_state(output_dir / f"checkpoint-{step}")
                if export_every and step % export_every == 0:
                    _export_artifact(accelerator, transformer, mllm, processor, output_dir, step, cfg)
        if step >= max_steps:
            break

    accelerator.save_state(output_dir / f"checkpoint-{step}")
    _export_artifact(accelerator, transformer, mllm, processor, output_dir, step, cfg)
    accelerator.end_training()


def _source_kinds(config_path: str | Path) -> list[dict[str, Any]]:
    from umm.post_training.sft.omnigen2.dataset import load_sources

    return load_sources(config_path)


def _vqa_loss(mllm: Any, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
    prompt_ids = batch["input_ids"].to(device)
    response_ids = batch["labels"].to(device)
    response_mask = response_ids.ne(-100)
    pad_id = int(batch["pad_token_id"])
    input_ids = torch.cat([prompt_ids, response_ids.masked_fill(~response_mask, pad_id)], dim=1)
    labels = torch.cat([torch.full_like(prompt_ids, -100), response_ids], dim=1)
    attention_mask = torch.cat([batch["attention_mask"].to(device), response_mask], dim=1)
    pixel_values = batch["pixel_values"]
    image_grid_thw = batch["image_grid_thw"]
    return mllm(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values.to(device) if pixel_values is not None else None,
        image_grid_thw=image_grid_thw.to(device) if image_grid_thw is not None else None,
        labels=labels,
    ).loss


def _generation_loss(
    transformer: Any,
    mllm: Any,
    vae: Any,
    transport: Any,
    freqs_cis: Any,
    batch: dict[str, Any],
    accelerator: Accelerator,
    dtype: torch.dtype,
    train_mllm: bool,
) -> torch.Tensor:
    input_ids = batch["input_ids"].to(accelerator.device)
    attention_mask = batch["attention_mask"].to(accelerator.device)
    if train_mllm:
        text_features = mllm(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
        ).hidden_states[-1]
    else:
        with torch.no_grad():
            text_features = mllm(
                input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
            ).hidden_states[-1]
    max_tokens = int(accelerator.unwrap_model(transformer).config.axes_lens[0]) - 128
    if text_features.shape[1] > max_tokens:
        text_features, attention_mask = text_features[:, -max_tokens:], attention_mask[:, -max_tokens:]
    with torch.no_grad():
        outputs = [_encode_latent(vae, image, dtype) for image in batch["output_images"]]
        references = [
            [_encode_latent(vae, image, dtype) for image in images] if images else None
            for images in batch["input_images"]
        ]
    loss_dict = transport.training_losses(
        transformer,
        outputs,
        {
            "text_hidden_states": text_features,
            "text_attention_mask": attention_mask,
            "ref_image_hidden_states": references,
            "freqs_cis": freqs_cis,
        },
        process_index=accelerator.process_index,
        num_processes=accelerator.num_processes,
        reduction="sum",
    )
    token_count = sum(item.numel() for item in outputs)
    global_count = accelerator.gather(torch.tensor(token_count, device=accelerator.device)).sum().item()
    return loss_dict["loss"].sum() * accelerator.gradient_state.num_steps * accelerator.num_processes / global_count


def main() -> None:
    parser = argparse.ArgumentParser(description="TorchUMM OmniGen2 joint SFT")
    parser.add_argument("--config", required=True)
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
