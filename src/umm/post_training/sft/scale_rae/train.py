"""Native CUDA/FSDP Phase-3 SFT for Scale-RAE.

This deliberately uses the public Scale-RAE model implementation, but not its
TPU/XLA trainer.  Checkpoints under ``checkpoints/`` are sharded training
snapshots; ``exports/step-*`` are complete HuggingFace model directories for
TorchUMM inference and evaluation.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler

from umm.core.config import load_config
from umm.post_training.sft.scale_rae.data import (
    ScaleRAESFTCollator,
    ScaleRAESFTDataset,
    sources_from_config,
)


def _train_config(path: str) -> dict[str, Any]:
    raw = load_config(path)
    cfg = raw.get("train", raw)
    if not isinstance(cfg, dict):
        raise ValueError("Scale-RAE SFT config must contain a mapping named `train`.")
    return cfg


def _repo_root(config_path: Path) -> Path:
    for parent in [config_path.parent, *config_path.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def _path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or "${" in value:
        raise ValueError(f"Scale-RAE SFT requires a resolved `{name}`.")
    return value


def _add_scale_rae_root(cfg: dict[str, Any]) -> Path:
    value = _required_string(cfg.get("scale_rae_root"), "scale_rae_root")
    root = Path(value).expanduser().resolve()
    if not (root / "scale_rae" / "model" / "language_model" / "scale_rae_qwen2.py").is_file():
        raise FileNotFoundError(f"Scale-RAE source not found at {root}.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _is_main() -> bool:
    return _rank() == 0


def _barrier() -> None:
    if _world_size() > 1:
        dist.barrier()


def _log(message: str) -> None:
    if _is_main():
        print(f"[scale-rae-sft] {message}", flush=True)


def _seed_everything(seed: int) -> None:
    seed = int(seed) + _rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_zstd_checkpoint(path: Path) -> dict[str, Any]:
    try:
        import zstandard as zstd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Loading an official TPU `model.pth.zstd` checkpoint requires `zstandard`."
        ) from exc
    with path.open("rb") as source, zstd.ZstdDecompressor().stream_reader(source) as reader:
        payload = torch.load(io.BytesIO(reader.read()), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected checkpoint payload in {path}.")
    return payload.get("model", payload)


def _load_model_and_tokenizer(model_path: str, device: torch.device) -> tuple[Any, Any, Any]:
    from transformers import AutoTokenizer

    from umm.post_training.sft.scale_rae.gpu_patch import install_gpu_sft_patch
    from scale_rae.model.language_model.scale_rae_qwen2 import (
        ScaleRAEQwenConfig,
        ScaleRAEQwenForCausalLM,
    )

    install_gpu_sft_patch()
    local_path = Path(model_path).expanduser()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    if tokenizer.convert_tokens_to_ids("<|endoftext|>") != tokenizer.unk_token_id:
        tokenizer.pad_token = "<|endoftext|>"
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = ScaleRAEQwenConfig.from_pretrained(model_path)

    zstd_checkpoint = local_path / "model.pth.zstd"
    if zstd_checkpoint.is_file():
        _log(f"loading official TPU artifact: {zstd_checkpoint}")
        model = ScaleRAEQwenForCausalLM(config)
        missing, unexpected = model.load_state_dict(_load_zstd_checkpoint(zstd_checkpoint), strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected tensors in {zstd_checkpoint}: {unexpected[:8]}")
        if missing:
            _log(f"TPU artifact leaves {len(missing)} tensors at checkpoint/default values.")
    else:
        model = ScaleRAEQwenForCausalLM.from_pretrained(
            model_path,
            config=config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
        )

    if getattr(model.config, "vision_loss_mode", None) not in {"query", "query-block"}:
        raise ValueError(
            "Phase-3 SFT needs a completed Scale-RAE Stage-2 checkpoint with "
            "`vision_loss_mode: query` (or `query-block`)."
        )
    if getattr(model, "vision_loss", None) not in {"diffusion-loss", "ddt-loss"}:
        raise ValueError("Phase-3 SFT needs a diffusion-loss Scale-RAE checkpoint.")

    towers = model.get_vision_tower_aux_list()
    if not towers or len(towers) != 1:
        raise NotImplementedError("Phase-3 GPU SFT currently supports one Scale-RAE vision tower.")
    for tower in towers:
        tower.load_model()
        tower.requires_grad_(False)
        tower.eval()

    model.config.use_cache = False
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    model.requires_grad_(True)
    for tower in towers:
        tower.requires_grad_(False)
    model.to(device=device, dtype=torch.bfloat16)
    # Frozen towers are held in a plain list by Scale-RAE and are not moved by
    # ``model.to``; keep them explicit and outside FSDP parameter sharding.
    for tower in towers:
        tower.to(device=device, dtype=torch.bfloat16)
        tower.eval()
    return model, tokenizer, towers[0].image_processor


def _wrap_fsdp(model: torch.nn.Module, device: torch.device, cpu_offload: bool) -> FSDP:
    layer_types = {
        type(module)
        for module in model.modules()
        if module.__class__.__name__ in {
            "Qwen2DecoderLayer",
            "LightningDiTBlock",
            "LuminaNextDiTBlock",
            "ResBlock",
        }
    }
    auto_wrap = None
    if layer_types:
        auto_wrap = lambda module, recurse, nonwrapped_numel: transformer_auto_wrap_policy(
            module,
            recurse,
            nonwrapped_numel,
            transformer_layer_cls=layer_types,
        )
    precision = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=precision,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
    )


def _optimizer(model: FSDP, cfg: dict[str, Any]) -> AdamW:
    learning_rate = float(cfg.get("learning_rate", 5.0e-6))
    diff_lr = float(cfg.get("diff_head_lr", learning_rate))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = diff_lr if "diff_head" in name else learning_rate
        decay = 0.0 if parameter.ndim <= 1 or name.endswith("bias") else weight_decay
        grouped.setdefault((lr, decay), []).append(parameter)
    if not grouped:
        raise RuntimeError("No trainable Scale-RAE parameters were found.")
    return AdamW(
        [{"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in grouped.items()],
        betas=tuple(float(value) for value in cfg.get("betas", [0.9, 0.95])),
        eps=float(cfg.get("adam_epsilon", 1.0e-8)),
    )


def _scheduler(optimizer: AdamW, cfg: dict[str, Any]) -> LambdaLR:
    total_steps = int(cfg["max_steps"])
    warmup_steps = int(cfg.get("warmup_steps", 0))
    schedule = str(cfg.get("lr_scheduler", "cosine"))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if schedule == "constant":
            return 1.0
        if schedule != "cosine":
            raise ValueError("optimization.lr_scheduler must be `cosine` or `constant`.")
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, multiplier)


def _checkpoint_path(output_dir: Path, step: int) -> Path:
    return output_dir / "checkpoints" / f"step-{step:08d}"


def _latest_checkpoint(output_dir: Path) -> Path | None:
    root = output_dir / "checkpoints"
    candidates = sorted(path for path in root.glob("step-*") if path.is_dir()) if root.is_dir() else []
    return candidates[-1] if candidates else None


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def _save_checkpoint(
    model: FSDP,
    optimizer: AdamW,
    scheduler: LambdaLR,
    output_dir: Path,
    step: int,
    epoch: int,
) -> Path:
    directory = _checkpoint_path(output_dir, step)
    directory.mkdir(parents=True, exist_ok=True)
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        payload = {
            "model": model.state_dict(),
            "optimizer": FSDP.optim_state_dict(model, optimizer),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "epoch": epoch,
            "rng": _rng_state(),
        }
    torch.save(payload, directory / f"rank-{_rank():05d}.pt")
    if _is_main():
        (directory / "state.json").write_text(
            json.dumps({"step": step, "epoch": epoch, "world_size": _world_size()}, indent=2),
            encoding="utf-8",
        )
    _barrier()
    return directory


def _load_checkpoint(
    model: FSDP,
    optimizer: AdamW,
    scheduler: LambdaLR,
    directory: Path,
) -> tuple[int, int]:
    path = directory / f"rank-{_rank():05d}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint {directory} has no state for rank {_rank()}; resume with the original world size."
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(FSDP.optim_state_dict_to_load(model, optimizer, payload["optimizer"]))
    scheduler.load_state_dict(payload["scheduler"])
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    torch.cuda.set_rng_state(payload["rng"]["cuda"])
    _barrier()
    return int(payload["step"]), int(payload["epoch"])


def _export_for_inference(
    model: FSDP,
    tokenizer: Any,
    output_dir: Path,
    step: int,
    source_model: str,
) -> Path:
    destination = output_dir / "exports" / f"step-{step:08d}"
    _barrier()
    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        state_dict = model.state_dict()
    if _is_main():
        destination.mkdir(parents=True, exist_ok=True)
        model.module.save_pretrained(destination, state_dict=state_dict, safe_serialization=True)
        tokenizer.save_pretrained(destination)
        (destination / "manifest.json").write_text(json.dumps({
            "format": "scale-rae-huggingface",
            "source_model": source_model,
            "step": step,
            "training": "torchumm-scale-rae-phase3-sft",
        }, indent=2), encoding="utf-8")
    _barrier()
    return destination


def _resume_directory(value: Any, output_dir: Path) -> Path | None:
    if value in (None, "", False):
        return None
    if value == "latest":
        return _latest_checkpoint(output_dir)
    path = Path(str(value)).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device=device, non_blocking=True) for key, value in batch.items()}


def validate_config(config_path: str) -> None:
    cfg = _train_config(config_path)
    for key in ("scale_rae_root", "model", "data", "output_dir"):
        if key not in cfg:
            raise ValueError(f"Scale-RAE SFT config is missing `{key}`.")
    if not isinstance(cfg["model"], dict) or not isinstance(cfg["data"], dict):
        raise ValueError("Scale-RAE SFT `model` and `data` must be mappings.")
    _required_string(cfg["model"].get("model_path"), "model.model_path")
    _required_string(cfg["output_dir"], "output_dir")
    _add_scale_rae_root(cfg)
    config = Path(config_path).resolve()
    sources_from_config(cfg["data"], config.parent)


def train(config_path: str) -> None:
    validate_config(config_path)
    cfg = _train_config(config_path)
    config_file = Path(config_path).resolve()
    repo_root = _repo_root(config_file)
    output_dir = _path(str(cfg["output_dir"]), repo_root)
    optimization = cfg.get("optimization", {}) or {}
    if not isinstance(optimization, dict) or int(optimization.get("max_steps", 0)) < 1:
        raise ValueError("optimization.max_steps must be a positive integer.")
    if not torch.cuda.is_available():
        raise RuntimeError("Scale-RAE GPU SFT requires CUDA.")

    _add_scale_rae_root(cfg)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if _world_size() == 1 and "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
    elif "RANK" in os.environ and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    _seed_everything(int(cfg.get("seed", 42)))
    output_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = cfg["model"]
    model_path = _required_string(model_cfg["model_path"], "model.model_path")
    model, tokenizer, image_processor = _load_model_and_tokenizer(model_path, device)
    max_length = int(cfg["data"].get("max_length", 1024))
    tokenizer.model_max_length = max_length
    model.config.tokenizer_model_max_length = max_length
    tokens_per_image = int(getattr(model.config, "vision_tower_aux_token_len_list", [0])[0])
    sources = sources_from_config(cfg["data"], config_file.parent)
    dataset = ScaleRAESFTDataset(
        sources=sources,
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=max_length,
        seed=int(cfg.get("seed", 42)),
        samples_per_epoch=cfg["data"].get("samples_per_epoch"),
        wrap_image_tokens=bool(getattr(model.config, "mm_use_im_start_end", False)),
    )
    dataset.set_tokens_per_image(tokens_per_image)
    sampler = DistributedSampler(dataset, num_replicas=_world_size(), rank=_rank(), shuffle=True)
    batch_size = int(optimization.get("batch_size", 1))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=int(optimization.get("num_workers", 0)),
        pin_memory=True,
        persistent_workers=int(optimization.get("num_workers", 0)) > 0,
        collate_fn=ScaleRAESFTCollator(tokenizer.pad_token_id),
    )
    if len(loader) == 0:
        raise ValueError("No training batches are available; reduce batch size or add data.")

    if bool(optimization.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
    model = _wrap_fsdp(model, device, bool(cfg.get("fsdp", {}).get("cpu_offload", False)))
    optimizer = _optimizer(model, optimization)
    scheduler = _scheduler(optimizer, optimization)
    accumulation = int(optimization.get("gradient_accumulation_steps", 1))
    if accumulation < 1:
        raise ValueError("optimization.gradient_accumulation_steps must be positive.")

    global_step = 0
    epoch = 0
    resume = _resume_directory(optimization.get("resume_from"), output_dir)
    if resume is not None:
        global_step, epoch = _load_checkpoint(model, optimizer, scheduler, resume)
        _log(f"resumed from {resume} at step {global_step}")

    max_steps = int(optimization["max_steps"])
    checkpoint_every = int(optimization.get("checkpoint_every", 0))
    export_every = int(optimization.get("export_every", 0))
    log_every = int(optimization.get("logging_steps", 10))
    max_grad_norm = float(optimization.get("max_grad_norm", 1.0))
    optimizer.zero_grad(set_to_none=True)
    model.train()
    while global_step < max_steps:
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        accumulated = 0
        for batch_index, batch in enumerate(loader):
            if global_step >= max_steps:
                break
            accumulated += 1
            should_step = accumulated == accumulation or batch_index == len(loader) - 1
            sync_context = contextlib.nullcontext() if should_step else model.no_sync()
            with sync_context:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model(**_move_batch(batch, device))
                    if output.loss is None:
                        raise RuntimeError("Scale-RAE returned no training loss.")
                    loss = output.loss / accumulation
                loss.backward()
            if not should_step:
                continue

            if max_grad_norm > 0:
                model.clip_grad_norm_(max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            accumulated = 0

            if global_step % max(1, log_every) == 0:
                logged_loss = output.loss.detach().float()
                dist.all_reduce(logged_loss, op=dist.ReduceOp.AVG)
                _log(
                    f"step={global_step} loss={logged_loss.item():.5f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e}"
                )
            if checkpoint_every and global_step % checkpoint_every == 0:
                _log(f"saving resumable checkpoint at step {global_step}")
                _save_checkpoint(model, optimizer, scheduler, output_dir, global_step, epoch)
            if export_every and global_step % export_every == 0:
                _log(f"exporting inference artifact at step {global_step}")
                _export_for_inference(model, tokenizer, output_dir, global_step, model_path)
        epoch += 1

    _save_checkpoint(model, optimizer, scheduler, output_dir, global_step, epoch)
    destination = _export_for_inference(model, tokenizer, output_dir, global_step, model_path)
    _log(f"finished at step {global_step}; inference artifact: {destination}")
    _barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    if args.check_config:
        validate_config(args.config)
        print("Scale-RAE SFT config is valid.")
        return
    train(args.config)


if __name__ == "__main__":
    main()
