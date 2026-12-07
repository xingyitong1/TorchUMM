"""Native small-model FSDP/activation-checkpoint/checkpoint-resume integration.

torchrun --standalone --nproc_per_node=4 -m \
    umm.post_training.reciprocal.bagel.smoke_distributed --output output/reciprocal/smoke
"""

import argparse
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from accelerate import init_empty_weights

from .test_model import tiny_model, toy_batch
from modeling.bagel.qwen2_navit import Qwen2MoTDecoderLayer
from modeling.bagel.siglip_navit import SiglipEncoderLayer
from ..predictor import PredictorBlock
from ..distributed import wrap_fsdp, save_checkpoint, load_checkpoint
from .train import backward_losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", default="sdpa", choices=["sdpa", "flex"])
    args = parser.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.manual_seed(42)
    device = torch.device("cuda", local)
    with init_empty_weights() if rank else nullcontext():
        model = tiny_model(None, args.backend).float()
    model = wrap_fsdp(model, (Qwen2MoTDecoderLayer, SiglipEncoderLayer, PredictorBlock), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    weights = dict(image=1., semantic=1., g2u=1., ce=1.)
    for step in range(2):
        for _ in range(2):
            batch = toy_batch(device, count=1 + rank % 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses, teacher = model("generation", batch)
            backward_losses(losses, weights, 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses, _ = model("g2u", batch, teacher)
            backward_losses(losses, weights, 2)
            count = len(batch["captions"])
            batch.update(image_counts=[1] * count, turns=[[([8, 9], False), ([10, 11], True)]] * count)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses, _ = model("understanding", batch)
            backward_losses(losses, weights, 2)
        norm = model.clip_grad_norm_(1.)
        assert torch.isfinite(norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if rank == 0:
            print(f"step={step + 1} grad_norm={norm.item():.5f}", flush=True)
    save_checkpoint(args.output, model, optimizer, scheduler, step=2, config={"smoke": True}, loader_states={})
    before = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
    restored, state = load_checkpoint(args.output, model, optimizer, scheduler)
    assert restored == 2 and state is not None
    for expected, actual in zip(before, model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print("PASS: all three branches, uneven packs, accumulation, activation recomputation, sharded checkpoint round trip", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
