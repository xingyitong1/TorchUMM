"""Validate full pretrained BAGEL forward/backward without Adam or EMA storage.

This diagnostic uses the native dataset, FSDP wrapper and activation checkpointing.
It does not perform optimizer updates or replace the native training entrypoint.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
import functools
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
)
from torch.utils.data import DataLoader
from transformers import set_seed
import yaml

from ...config import MethodConfig
from ..data.dataset_base import DataConfig, PackedDataset, collate_wrapper
from ..modeling.loading import build_model
from .fsdp_utils import FSDPConfig, fsdp_wrapper, grad_checkpoint_check_fn


def gradient_norms(model):
    names = ("vision", "connector", "predictor", "language", "other")
    squared = torch.zeros(len(names), device="cuda", dtype=torch.float64)
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        assert parameter.grad.dtype == torch.float32, (name, parameter.grad.dtype)
        group = next((label for prefix, label in (
            ("vit_model.", "vision"), ("connector.", "connector"),
            ("g2u_predictor.", "predictor"), ("language_model.", "language"),
        ) if prefix in name), "other")
        squared[names.index(group)] += parameter.grad.norm().double().square()
    dist.all_reduce(squared)
    assert torch.isfinite(squared).all(), squared
    return dict(zip(names, squared.sqrt().tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--expected-tokens", type=int, default=2048)
    parser.add_argument("--semantic-offset", type=float, default=0.)
    parser.add_argument("--train-generation-connector", action="store_true")
    parser.add_argument("--train-generation-encoder", action="store_true")
    args = parser.parse_args()
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    rank, world = dist.get_rank(), dist.get_world_size()
    set_seed(42 + rank)
    started = time.monotonic()
    method = MethodConfig(semantic_offset=args.semantic_offset,
                          freeze_generation_encoder=not args.train_generation_encoder,
                          freeze_generation_connector=not args.train_generation_connector)
    raw, vae, tokenizer = build_model(args.model_path, method, materialize=rank == 0)
    count = sum(p.numel() for p in raw.parameters())
    if rank != 0:
        # Empty CPU storage avoids four full FP32 host copies. The native wrapper
        # broadcasts rank zero's pretrained parameters AND buffers before sharding.
        raw.to_empty(device="cpu")
    config = FSDPConfig("HYBRID_SHARD", "BACKWARD_PRE", False, 1, world)
    model = fsdp_wrapper(raw, config)
    apply_activation_checkpointing(model, check_fn=grad_checkpoint_check_fn,
        checkpoint_wrapper_fn=functools.partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT))
    assert all(p.dtype == torch.float32 for p in model.parameters())
    model.train()
    vae.to(device).eval()
    if rank == 0:
        print(f"Loaded {count:,} parameters, FP32 shards, native BF16 mixed precision", flush=True)

    with open(args.dataset_config) as stream:
        metadata = yaml.safe_load(stream)
    metadata["t2i_pretrain"]["reciprocal"] = True
    dataset = PackedDataset(
        DataConfig(deepcopy(metadata), max_latent_size=64), tokenizer,
        raw.special_tokens, rank, world, 0,
        expected_num_tokens=args.expected_tokens,
        max_num_tokens=args.max_tokens, max_num_tokens_per_sample=args.max_tokens,
        prefer_buffer_before=args.expected_tokens, use_flex=True,
    )
    dataset.set_epoch(42)
    loader = iter(DataLoader(dataset, batch_size=1, num_workers=0,
                             collate_fn=collate_wrapper(), pin_memory=True))
    records = []
    for phase in ("mixed_training", "generation_gradient_routing"):
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        phase_start = time.monotonic()
        data = next(loader).cuda(device).to_dict()
        indexes = data.pop("batch_data_indexes")
        data.pop("ce_loss_weights")
        assert data["reciprocal_pairs"] and data["ce_loss_indexes"].numel()
        seen = []
        hook = raw.vit_model.register_forward_pre_hook(
            lambda module, inputs, kwargs: seen.append(len(kwargs["packed_pixel_values"])),
            with_kwargs=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                data["padded_latent"] = vae.encode(data.pop("padded_images"))
            output = model(**data)
        hook.remove()
        assert seen == [len(data["packed_vit_tokens"])], seen
        teacher = output.pop("teacher")
        assert teacher and all(not target.requires_grad for target in teacher["targets"])
        totals = {}
        loss = 0
        for key in ("ce", "mse", "semantic"):
            values = output[key] if key == "ce" else output[key].mean(-1)
            total = torch.tensor(values.numel(), device=device)
            dist.all_reduce(total)
            assert total > 0
            mean = values.sum() * world / total
            assert torch.isfinite(mean), (key, mean)
            totals[key] = mean.detach().item()
            if phase == "mixed_training" or key != "ce":
                loss = loss + mean
        loss.backward()
        main_grads = gradient_norms(model)
        assert main_grads["language"] > 0
        if phase == "mixed_training":
            assert main_grads["vision"] > 0 and main_grads["connector"] > 0
        else:
            assert (main_grads["vision"] == 0) == method.freeze_generation_encoder, main_grads
            assert (main_grads["connector"] == 0) == method.freeze_generation_connector, main_grads
            model.zero_grad(set_to_none=True)  # Isolate G2U gradients in this phase.
        del loss, output, mean, values
        seen = []
        hook = raw.vit_model.register_forward_pre_hook(
            lambda module, inputs, kwargs: seen.append(len(kwargs["packed_pixel_values"])),
            with_kwargs=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            auxiliary, _ = model(task="g2u", g2u_batch=teacher["batch"], teacher=teacher)
        hook.remove()
        numerator, local_count = auxiliary["g2u"]
        total = torch.tensor(local_count, device=device)
        dist.all_reduce(total)
        g2u = numerator * world / total
        assert torch.isfinite(g2u)
        g2u.backward()
        aux_grads = gradient_norms(model)
        assert all(aux_grads[key] > 0 for key in ("vision", "connector", "predictor", "language"))
        assert len(seen) == 1
        expected_visible = sum(max(1, min(data["vit_token_seqlens"][i].item() - 1,
            int(data["vit_token_seqlens"][i].item() * (1 - method.mask_ratio))))
            for i, _ in data["reciprocal_pairs"])
        assert seen == [expected_visible], (seen, expected_visible)
        totals["g2u"] = g2u.detach().item()
        torch.cuda.synchronize()
        local = dict(rank=rank, phase=phase, losses=totals,
                     sequence_length=data["sequence_length"], paired_images=len(data["reciprocal_pairs"]),
                     full_vit_tokens=len(data["packed_vit_tokens"]), masked_visible_tokens=seen[0],
                     teacher_target_shapes=[list(target.shape) for target in teacher["targets"]],
                     main_gradient_norms=main_grads, auxiliary_gradient_norms=aux_grads,
                     auxiliary_gradients_accumulated=phase == "mixed_training",
                     peak_allocated_GiB=torch.cuda.max_memory_allocated() / 1024**3,
                     peak_reserved_GiB=torch.cuda.max_memory_reserved() / 1024**3,
                     seconds=time.monotonic() - phase_start, data_indexes=indexes)
        gathered = [None] * world
        dist.all_gather_object(gathered, local)
        records.extend(gathered)
        if rank == 0:
            print(json.dumps(dict(phase=phase, ranks=gathered)), flush=True)
        del teacher, auxiliary, numerator, g2u, data

    if rank == 0:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(dict(
            passed=True, parameters=count, world_size=world, method=asdict(method),
            optimizer_updates=0, ema=False, records=records,
            seconds=time.monotonic() - started), indent=2))
        print("PASS: full pretrained native mixed/G2U backwards and branch gradient routing", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
