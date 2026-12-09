"""Exercise native FSDP/EMA with T2I-empty ranks and an auxiliary G2U backward."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
import functools
import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl,
)

from ..test_reciprocal import tiny_model, native_batch
from .fsdp_utils import (FSDPConfig, FSDPCheckpoint, fsdp_wrapper, fsdp_ema_setup,
                         fsdp_ema_update, grad_checkpoint_check_fn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--shard-size', type=int)
    parser.add_argument('--train-generation-connector', action='store_true')
    parser.add_argument('--train-generation-encoder', action='store_true')
    args = parser.parse_args()
    device = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', timeout=timedelta(seconds=120))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42 + rank)
    raw = tiny_model(None).float()
    raw.method.freeze_generation_connector = not args.train_generation_connector
    raw.method.freeze_generation_encoder = not args.train_generation_encoder
    method = asdict(raw.method)
    shards = args.shard_size or world
    config = FSDPConfig('HYBRID_SHARD' if args.shard_size else 'FULL_SHARD',
                        'BACKWARD_PRE', False, world // shards, shards)
    ema = fsdp_ema_setup(deepcopy(raw), config)
    model = fsdp_wrapper(raw, config)
    if args.shard_size:
        checksum = torch.stack([p.detach().float().sum() for p in model.parameters()]).sum()
        replicas = [torch.zeros_like(checksum) for _ in range(world)]
        dist.all_gather(replicas, checksum)
        for i in range(shards, world):
            torch.testing.assert_close(replicas[i], replicas[i % shards], rtol=0, atol=0)
    apply_activation_checkpointing(model, check_fn=grad_checkpoint_check_fn,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    before = [p.detach().clone() for p in ema.parameters()]
    for _ in range(2):
        data = native_batch(device, pairs=rank % 2 == 0, count=1 + rank % 2)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(**data)
        loss = 0
        for key in ('ce', 'mse', 'semantic'):
            values = output[key] if key == 'ce' else output[key].mean(-1)
            count = torch.tensor(values.numel(), device=device)
            dist.all_reduce(count)
            loss = loss + values.sum() * world / count.clamp_min(1)
        (loss / 2).backward()
        teacher = output['teacher']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            extra, _ = model(task='g2u', g2u_batch=teacher['batch'] if teacher else None, teacher=teacher)
        total, n = extra['g2u']
        count = torch.tensor(n, device=device)
        dist.all_reduce(count)
        (total * world / count / 2).backward()
    norm = model.clip_grad_norm_(1.)
    assert torch.isfinite(norm)
    optimizer.step()
    scheduler.step()
    fsdp_ema_update(ema, model, decay=0.5)
    for previous, current, averaged in zip(before, model.parameters(), ema.parameters()):
        expected = previous * 0.5 + current.detach() * 0.5 if current.requires_grad else previous
        torch.testing.assert_close(averaged, expected)
    optimizer.zero_grad()
    FSDPCheckpoint.fsdp_save_ckpt(args.output, 0, model, ema, optimizer, scheduler,
                                  [{'rank': r} for r in range(world)], logging.getLogger('smoke'), config,
                                  metadata={'method': method, 'model_path': 'small-native-test'})
    optimizer, scheduler, step, status = FSDPCheckpoint.try_load_train_state(
        str(Path(args.output) / '0000000'), optimizer, scheduler, config)
    assert step == 1 and status == {'rank': rank}
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print('PASS: native FSDP, accumulation, empty-pair ranks, activation checkpointing, EMA arithmetic, native checkpoint/optimizer/data-status restore', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
