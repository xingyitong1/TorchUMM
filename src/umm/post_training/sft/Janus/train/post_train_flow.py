#!/usr/bin/env python
"""Joint generation / understanding SFT on the native JanusFlow model."""
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

# Prefer the source beside this script; copying the Janus directory is sufficient.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from diffusers import AutoencoderKL
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import HfArgumentParser

from janus.janusflow.models import MultiModalityCausalLM, VLChatProcessor
from flow_data import FlowDataset, GenerationCollator, UnderstandingCollator, drop_condition
from flow_runtime import DataStream, load_training_state, save_checkpoint


@dataclass
class FlowArguments:
    model_path: str = "deepseek-ai/JanusFlow-1.3B"
    vae_path: str = "stabilityai/sdxl-vae"
    generation_data: str = ""
    understanding_data: str = ""
    generation_image_root: str | None = None
    understanding_image_root: str | None = None
    output_dir: str = "output/janus_flow/sft"
    resume_from: str | None = None
    image_size: int = 384
    max_length: int = 4096
    # H100 80 GB starting budget, shared with the repository example config.
    generation_batch_size: int = 4
    understanding_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    sync_each_microbatch: bool = False
    total_steps: int = 1000
    lr: float = 2e-5
    min_lr: float = 0.0
    warmup_steps: int = 100
    lr_scheduler: str = "constant"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    flow_loss_weight: float = 1.0
    ce_loss_weight: float = 1.0
    repa_loss_weight: float = 1.0
    repa_layer: int = 6
    time_distribution: str = "logit_normal"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    cfg_dropout: float = 0.1
    freeze_vision: bool = False
    freeze_language: bool = False
    gradient_checkpointing: bool = True
    precision: str = "bf16"
    attention_backend: str = "sdpa"
    ema_decay: float = 0.99
    num_workers: int = 4
    seed: int = 42
    deterministic: bool = False
    log_every: int = 10
    save_every: int = 200

    def validate(self):
        if not self.generation_data and not self.understanding_data:
            raise ValueError("Set generation_data and/or understanding_data.")
        for key in ("total_steps", "generation_batch_size", "understanding_batch_size",
                    "gradient_accumulation_steps", "max_length", "log_every", "save_every"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive.")
        if self.image_size <= 0 or self.image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16.")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("precision must be bf16 or fp32; the SDXL VAE does not support fp16 here.")
        if self.attention_backend not in ("sdpa", "eager", "flash_attention_2"):
            raise ValueError("Unknown attention_backend.")
        if self.time_distribution not in ("logit_normal", "uniform"):
            raise ValueError("Unknown time_distribution.")
        if not 0 <= self.cfg_dropout <= 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("Invalid CFG probability or EMA decay.")
        if self.lr <= 0 or not 0 <= self.min_lr <= self.lr or self.warmup_steps < 0 or self.num_workers < 0:
            raise ValueError("Invalid learning rate, warmup or worker count.")
        if self.logit_std <= 0 or self.max_grad_norm <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid time distribution or optimizer settings.")
        if self.lr_scheduler not in ("constant", "cosine"):
            raise ValueError("lr_scheduler must be constant or cosine.")
        if min(self.flow_loss_weight, self.ce_loss_weight, self.repa_loss_weight) < 0:
            raise ValueError("Loss weights cannot be negative.")
        if self.generation_data and self.flow_loss_weight <= 0:
            raise ValueError("Generation SFT requires a positive flow_loss_weight.")
        if self.understanding_data and self.ce_loss_weight <= 0:
            raise ValueError("Understanding SFT requires a positive ce_loss_weight.")


def sample_times(batch_size, args, device):
    if args.time_distribution == "uniform":
        return torch.rand(batch_size, device=device)
    return (torch.randn(batch_size, device=device) * args.logit_std + args.logit_mean).sigmoid()


def make_scheduler(optimizer, args):
    def scale(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        if args.lr_scheduler == "constant":
            return 1.0
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.total_steps - args.warmup_steps))
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def train(args):
    args.validate()
    if args.deterministic:
        # Set before CUDA context creation. Deterministic SDPA/SigLIP backward
        # is needed for bitwise checkpoint continuation in mixed precision.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cpu" and args.precision != "fp32":
        raise ValueError("Use precision=fp32 for CPU debugging.")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    source = args.resume_from or args.model_path
    if args.resume_from and not (Path(source) / "complete.json").is_file():
        raise ValueError("resume_from must be a complete step checkpoint.")
    processor = VLChatProcessor.from_pretrained(source)
    # FP32 master parameters and optimizer; BF16 autocast for compute.
    model = MultiModalityCausalLM.from_pretrained(source, torch_dtype=torch.float32)
    if not hasattr(model, "vision_gen_enc_model"):
        raise ValueError("model_path must be a JanusFlow checkpoint, not Janus/Janus-Pro.")
    model.language_model.config._attn_implementation = args.attention_backend
    use_repa = bool(args.generation_data and args.repa_loss_weight)
    if use_repa:
        model.enable_repa(args.repa_layer)
    elif model.repa_head is not None:
        model.repa_head.requires_grad_(False)
    if args.freeze_vision or not args.understanding_data:
        model.vision_und_enc_model.requires_grad_(False)
        model.vision_und_enc_aligner.requires_grad_(False)
        model.beg_of_und_embed.requires_grad_(False)
    if args.freeze_language:
        model.language_model.requires_grad_(False)
    elif not args.understanding_data:
        model.language_model.lm_head.requires_grad_(False)
    if not args.generation_data:
        for name, param in model.named_parameters():
            if name.startswith("vision_gen_"):
                param.requires_grad_(False)
    model.to(device).train()
    if args.freeze_vision or not args.understanding_data:
        model.vision_und_enc_model.eval()
    if args.gradient_checkpointing:
        model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Native SigLIP supports timm activation checkpointing.
        tower = model.vision_und_enc_model.vision_tower
        if hasattr(tower, "set_grad_checkpointing") and not args.freeze_vision:
            tower.set_grad_checkpointing(True)
    vae = None
    if args.generation_data:
        vae = AutoencoderKL.from_pretrained(args.vae_path, torch_dtype=torch.float32).to(device).eval()
        vae.requires_grad_(False)
    streams = {}
    for task, manifest, root, batch_size, collator in (
        ("generation", args.generation_data, args.generation_image_root, args.generation_batch_size,
         GenerationCollator(processor, args.max_length, use_repa)),
        ("understanding", args.understanding_data, args.understanding_image_root, args.understanding_batch_size,
         UnderstandingCollator(processor, args.max_length)),
    ):
        if not manifest:
            continue
        dataset = FlowDataset(manifest, root, args.image_size, args.seed, task == "generation")
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=args.seed, drop_last=False)
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=args.num_workers,
                            collate_fn=collator, pin_memory=device.type == "cuda", drop_last=False,
                            generator=torch.Generator().manual_seed(args.seed + rank))
        streams[task] = DataStream(loader)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay,
                                 fused=device.type == "cuda")
    scheduler = make_scheduler(optimizer, args)
    ema = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad} if args.ema_decay else None
    wrapped = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None,
                                      find_unused_parameters=True, broadcast_buffers=False,
                                      gradient_as_bucket_view=True) if world > 1 else model
    start_step = 0
    if args.resume_from:
        start_step = load_training_state(source, optimizer, scheduler, streams, ema, device, asdict(args))
    else:
        # The initialized parameters are identical across ranks; stochastic inputs differ.
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
    if rank == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        print(json.dumps({"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                          "world_size": world, "tasks": list(streams)}), flush=True)
    for step in range(start_step + 1, args.total_steps + 1):
        tick = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # Normalize over ALL ranks and accumulation microbatches, not rank means.
        batches = {task: [stream.next() for _ in range(args.gradient_accumulation_steps)]
                   for task, stream in streams.items()}
        counts = torch.zeros(3, dtype=torch.float64, device=device)
        for task, microbatches in batches.items():
            for batch in microbatches:
                if task == "generation":
                    counts[0] += batch["input_ids"].shape[0]
                else:
                    counts[1] += (batch["labels"][:, 1:] != -100).sum().item()
                    counts[2] += batch["input_ids"].shape[0]
        if world > 1:
            dist.all_reduce(counts)
        optimizer.zero_grad(set_to_none=True)
        metrics = torch.zeros(3, dtype=torch.float64, device=device)
        for task, microbatches in batches.items():
            for micro, cpu_batch in enumerate(microbatches):
                batch = {k: v.to(device, non_blocking=True) for k, v in cpu_batch.items()}
                if task == "generation":
                    with torch.no_grad():
                        # SDXL encoder uses FP32; scale exactly once, outside autocast.
                        batch["latents"] = (vae.encode(batch.pop("images").float()).latent_dist.sample()
                                            * vae.config.scaling_factor).to(dtype)
                    batch["input_ids"], batch["attention_mask"] = drop_condition(
                        batch["input_ids"], batch["attention_mask"], processor.pad_id, args.cfg_dropout)
                    batch["timesteps"] = sample_times(batch["input_ids"].shape[0], args, device)
                # no_sync saves communication but can allocate a full additional
                # gradient set beside DDP bucket views after set_to_none=True.
                # Synchronizing each microbatch trades bandwidth for lower memory.
                defer_sync = world > 1 and not args.sync_each_microbatch and micro + 1 < len(microbatches)
                sync = wrapped.no_sync() if defer_sync else nullcontext()
                with sync:
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                        losses = wrapped(task=task, **batch)
                        if task == "generation":
                            loss = (args.flow_loss_weight * losses["flow_sum"] +
                                    args.repa_loss_weight * losses["repa_sum"]) * (world / counts[0])
                            metrics[0] += losses["flow_sum"].detach()
                            metrics[1] += losses["repa_sum"].detach()
                        else:
                            loss = args.ce_loss_weight * losses["ce_sum"] * (world / counts[1])
                            metrics[2] += losses["ce_sum"].detach()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite {task} loss at step {step}")
                    loss.backward()
                del losses, loss, batch
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in ema:
                        ema[name].lerp_(param.detach(), 1 - args.ema_decay)
        if step % args.log_every == 0 or step == 1:
            if world > 1:
                dist.all_reduce(metrics)
            runtime = torch.tensor([
                time.perf_counter() - tick,
                torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
                torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0,
            ], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(runtime, op=dist.ReduceOp.MAX)
            metrics[:2] /= counts[0].clamp_min(1)
            metrics[2] /= counts[1].clamp_min(1)
            if rank == 0:
                print(json.dumps({"step": step, "flow": metrics[0].item(), "repa": metrics[1].item(),
                                  "ce": metrics[2].item(), "grad_norm": grad_norm.item(),
                                  "lr": scheduler.get_last_lr()[0],
                                  "generation_samples": int(counts[0].item()),
                                  "understanding_samples": int(counts[2].item()),
                                  "answer_tokens": int(counts[1].item()),
                                  "step_seconds": runtime[0].item(),
                                  "peak_allocated_gib": runtime[1].item(),
                                  "peak_reserved_gib": runtime[2].item(),
                                  "loaders": {name: stream.state_dict() for name, stream in streams.items()}}), flush=True)
        if step % args.save_every == 0 or step == args.total_steps:
            save_checkpoint(args.output_dir, step, model, processor, optimizer, scheduler, streams, ema, asdict(args))
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    (args,) = HfArgumentParser(FlowArguments).parse_args_into_dataclasses()
    train(args)
