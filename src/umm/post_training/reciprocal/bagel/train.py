"""torchrun entry point; also launched by `umm train --config ...`."""

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

# A copied reciprocal/ directory can be launched directly, without TorchUMM.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "reciprocal.bagel"

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from ..config import MethodConfig, load_config
from ..distributed import wrap_fsdp, save_checkpoint, load_checkpoint
from ..predictor import PredictorBlock
from .data import JsonlImages, collate_images, to_device, encode_latents
from .loading import build_model
from modeling.bagel.qwen2_navit import Qwen2MoTDecoderLayer
from modeling.bagel.siglip_navit import SiglipEncoderLayer


class RepeatingLoader:
    def __init__(self, loader, state=None):
        self.loader = loader
        self.epoch = (state or {}).get("epoch", 0)
        self.offset = (state or {}).get("offset", 0)
        self.iterator = None

    def __next__(self):
        if self.iterator is None:
            self.loader.sampler.set_epoch(self.epoch)
            self.iterator = iter(self.loader)
            for _ in range(self.offset):
                next(self.iterator)
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.epoch += 1
            self.offset = 0
            self.loader.sampler.set_epoch(self.epoch)
            self.iterator = iter(self.loader)
            batch = next(self.iterator)
        self.offset += 1
        return batch

    def state_dict(self):
        return {"epoch": self.epoch, "offset": self.offset}


def make_loader(data, task, tokenizer, seed, state):
    dataset = JsonlImages(data[f"{task}_jsonl"], image_root=data.get(f"{task}_image_root"), task=task,
                         tokenizer=tokenizer, vit_edge=data.get("vit_edge", 448), image_edge=data.get("image_edge", 512))
    sampler = DistributedSampler(dataset, shuffle=True, seed=seed, drop_last=False)
    workers = data.get("num_workers", 4)
    loader = DataLoader(dataset, sampler=sampler, batch_size=data.get(f"{task}_batch_size", 1),
                        num_workers=workers, pin_memory=True, collate_fn=collate_images,
                        persistent_workers=workers > 0,
                        **({"prefetch_factor": data.get("prefetch_factor", 2)} if workers else {}),
                        generator=torch.Generator().manual_seed(seed + dist.get_rank()))
    return RepeatingLoader(loader, state)


def backward_losses(losses, weights, accumulation):
    names = list(losses)
    sums = torch.stack([losses[name][0] for name in names])
    counts = sums.new_tensor([losses[name][1] for name in names])
    dist.all_reduce(counts)
    if (counts == 0).any():
        raise RuntimeError(f"Empty global loss: {names}")
    # FSDP averages gradients across ranks, so undo that averaging here before
    # dividing by the actual global token counts (packs can have unequal sizes).
    scaled = sums * dist.get_world_size() / counts
    loss = sum(value * weights[name] for name, value in zip(names, scaled)) / accumulation
    loss.backward()
    return {name: value.detach() / accumulation for name, value in zip(names, scaled)}


def run(cfg):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    rank = dist.get_rank()
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    method = MethodConfig(**cfg.get("method", {}))
    cfg = {**cfg, "method": asdict(method)}
    training = cfg.get("training", {})
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[training.get("parameter_dtype", "float32")]
    model, vae, tokenizer = build_model(cfg["model_path"], method, materialize=rank == 0, dtype=dtype)
    model = wrap_fsdp(model, (Qwen2MoTDecoderLayer, SiglipEncoderLayer, PredictorBlock), device,
                      checkpoint_activations=training.get("activation_checkpointing", True),
                      shard_size=training.get("shard_size"))
    vae.to(device).eval()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=training.get("lr", 2e-5), weight_decay=training.get("weight_decay", 0.0),
                                  betas=tuple(training.get("betas", [0.9, 0.95])),
                                  fused=training.get("fused_optimizer", True))
    total_steps = int(training.get("total_steps", 10000))
    warmup = int(training.get("warmup_steps", 100))
    accumulation = int(training.get("gradient_accumulation_steps", 1))
    if total_steps < 1 or accumulation < 1:
        raise ValueError("total_steps and gradient_accumulation_steps must be positive")
    def lr_factor(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    start, rank_state = 0, None
    if training.get("resume_from"):
        start, rank_state = load_checkpoint(training["resume_from"], model, optimizer, scheduler)
    loader_states = rank_state["loaders"] if rank_state else {}
    loaders = {}
    if method.image_loss_weight or method.semantic_loss_weight or method.g2u_loss_weight:
        loaders["generation"] = make_loader(cfg["data"], "generation", tokenizer, seed, loader_states.get("generation"))
    if method.ce_loss_weight:
        loaders["understanding"] = make_loader(cfg["data"], "understanding", tokenizer, seed + 1, loader_states.get("understanding"))
    if not loaders:
        raise ValueError("At least one training loss must be enabled")
    if rank_state:
        torch.set_rng_state(rank_state["cpu_rng"])
        torch.cuda.set_rng_state(rank_state["cuda_rng"])
    weights = dict(image=method.image_loss_weight, semantic=method.semantic_loss_weight,
                   g2u=method.g2u_loss_weight, ce=method.ce_loss_weight)
    out = Path(training.get("output_dir", "output/reciprocal/bagel"))
    out.mkdir(parents=True, exist_ok=True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step in range(start, total_steps):
        tick = time.perf_counter()
        metrics = {}
        for _ in range(accumulation):
            if "generation" in loaders:
                batch = to_device(next(loaders["generation"]), device)
                # Text CFG drops only the caption, never the clean semantic target.
                dropout = cfg["data"].get("text_dropout", 0.1)
                drop = torch.rand(len(batch["captions"]), device=device) < dropout
                batch["captions"] = [[] if skip else ids for ids, skip in zip(batch["captions"], drop.tolist())]
                generation_context = nullcontext if method.image_loss_weight or method.semantic_loss_weight else torch.no_grad
                with generation_context(), torch.autocast("cuda", dtype=torch.bfloat16):
                    batch["latents"] = encode_latents(vae, batch.pop("images"))
                    losses, teacher = model("generation", batch)
                if method.image_loss_weight or method.semantic_loss_weight:
                    values = backward_losses(losses, weights, accumulation)
                    for name, value in values.items():
                        metrics[name] = metrics.get(name, 0) + value
                # No generator graph is retained by the teacher targets.
                del losses
                if method.g2u_loss_weight:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        losses, _ = model("g2u", batch, teacher)
                    metrics["g2u"] = metrics.get("g2u", 0) + backward_losses(losses, weights, accumulation)["g2u"]
                del teacher, batch
            if "understanding" in loaders:
                batch = to_device(next(loaders["understanding"]), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses, _ = model("understanding", batch)
                metrics["ce"] = metrics.get("ce", 0) + backward_losses(losses, weights, accumulation)["ce"]
                del batch, losses
        norm = model.clip_grad_norm_(training.get("max_grad_norm", 1.0))
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {step + 1}: {norm}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if (step + 1) % training.get("log_every", 1) == 0:
            names = list(metrics)
            values = torch.stack([metrics[name] for name in names])
            dist.all_reduce(values)
            record = {name: value.item() / dist.get_world_size() for name, value in zip(names, values)}
            record.update(step=step + 1, grad_norm=norm.item(), lr=scheduler.get_last_lr()[0], seconds=time.perf_counter() - tick)
            if rank == 0:
                print(json.dumps(record), flush=True)
                with (out / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
        if (step + 1) % training.get("save_every", 1000) == 0 or step + 1 == total_steps:
            save_checkpoint(out / f"step-{step + 1:07d}", model, optimizer, scheduler, step=step + 1, config=cfg,
                            loader_states={name: loader.state_dict() for name, loader in loaders.items()})
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    raw = load_config(args.config)
    run(raw.get("train", raw))


if __name__ == "__main__":
    main()
