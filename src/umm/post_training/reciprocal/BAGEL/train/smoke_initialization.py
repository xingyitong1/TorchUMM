"""Distributed checks for streamed initialization, EMA resume and atomic saves."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import resource
from time import monotonic

from accelerate import init_empty_weights
from safetensors.torch import save_file
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig

from ...config import MethodConfig
from ..modeling.loading import build_model
from ..test_reciprocal import tiny_model, native_batch
from .checkpoint_utils import complete_checkpoints
from .fsdp_utils import FSDPConfig, FSDPCheckpoint, CheckpointIOError, fsdp_ema_update
from .initialization import initialize_fsdp_models, NEW_PARAMETERS, POSITION_PARAMETERS


def meta_tiny():
    with init_empty_weights(include_buffers=False):
        raw = tiny_model(None).float()
        raw.register_buffer('checkpoint_probe', torch.tensor([-float(dist.get_rank())]))
    return raw


def assert_equal_shards(a, b):
    for first, second in zip(a.parameters(), b.parameters()):
        assert first.dtype == second.dtype == torch.float32
        assert first.shape == second.shape and torch.equal(first, second)
        assert torch.isfinite(first).all()


def full_state(model):
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(rank0_only=True, offload_to_cpu=True)):
        return model.state_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--shard-size', type=int)
    parser.add_argument('--model-path', help='Full pretrained initialization-only test; no optimizer allocation')
    args = parser.parse_args()
    device = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42 + rank)
    started = monotonic()
    output = Path(args.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    shards = args.shard_size or world
    config = FSDPConfig('HYBRID_SHARD' if args.shard_size else 'FULL_SHARD',
                        'BACKWARD_PRE', False, world // shards, shards)
    logger = logging.getLogger('stream-init-smoke')
    logging.basicConfig(level=logging.INFO)
    base_state = None
    if args.model_path:
        raw, vae, _ = build_model(args.model_path, MethodConfig(), materialize=False)
        del vae
        source = Path(args.model_path)
    else:
        source = output / 'base'
        if rank == 0:
            source.mkdir()
            reference = tiny_model(None).float()
            reference.register_buffer('checkpoint_probe', torch.tensor([4.25]))
            base_state = {k: v.contiguous() for k, v in reference.state_dict().items() if not k.startswith(NEW_PARAMETERS)}
            save_file(base_state, source / 'ema.safetensors')
            del reference
        dist.barrier()
        raw = meta_tiny()
    assert all(p.is_meta for p in raw.parameters())
    parameter_count = sum(p.numel() for p in raw.parameters())
    predictor_count = sum(p.numel() for p in raw.g2u_predictor.parameters())
    method = asdict(raw.method)
    model, ema = initialize_fsdp_models(raw, deepcopy(raw), str(source), config, logger, from_ema=True)
    assert_equal_shards(model, ema)
    if args.model_path:
        record = dict(rank=rank, parameters=parameter_count, predictor_parameters=predictor_count,
                      max_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
                      max_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                      max_cuda_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                      seconds=monotonic() - started)
        records = [None] * world
        dist.all_gather_object(records, record)
        if rank == 0:
            (output / 'initialization.json').write_text(json.dumps(records, indent=2))
            print('PASS full pretrained streamed initialization and exact sharded EMA copy:', json.dumps(records), flush=True)
        dist.destroy_process_group()
        return

    assert torch.equal(model.checkpoint_probe, torch.tensor([4.25], device=device))
    loaded = full_state(model)
    if rank == 0:
        for name, expected in base_state.items():
            if name not in POSITION_PARAMETERS:
                torch.testing.assert_close(loaded[name].cpu(), expected, rtol=0, atol=0)
    del loaded, base_state
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    root = output / 'checkpoints'
    for step in range(2):
        previous_ema = [p.detach().clone() for p in ema.parameters()]
        data = native_batch(device, pairs=rank % 2 == 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            losses = model(**data)
        total = sum(losses[k].sum() / max(1, losses[k].numel()) for k in ('ce', 'mse', 'semantic'))
        total.backward()
        teacher = losses['teacher']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            auxiliary, _ = model(task='g2u', g2u_batch=teacher['batch'] if teacher else None, teacher=teacher)
        value, count = auxiliary['g2u']
        (value / max(1, count)).backward()
        assert torch.isfinite(model.clip_grad_norm_(1.))
        optimizer.step()
        scheduler.step()
        fsdp_ema_update(ema, model, decay=0.5)
        for previous, current, averaged in zip(previous_ema, model.parameters(), ema.parameters()):
            expected = previous * 0.5 + current.detach() * 0.5 if current.requires_grad else previous
            torch.testing.assert_close(averaged, expected)
        optimizer.zero_grad()
        FSDPCheckpoint.fsdp_save_ckpt(str(root), step, model, ema, optimizer, scheduler,
            [{'rank': r} for r in range(world)], logger, config,
            metadata={'method': method, 'model_path': str(source)})
    assert [p.name for p in complete_checkpoints(root)] == ['0000001']
    resumed = meta_tiny()
    restored, restored_ema = initialize_fsdp_models(resumed, deepcopy(resumed), str(root / '0000001'), config, logger)
    assert_equal_shards(model, restored)
    assert_equal_shards(ema, restored_ema)
    assert restored.checkpoint_probe.item() == restored_ema.checkpoint_probe.item() == 4.25
    fresh_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
    fresh_scheduler = torch.optim.lr_scheduler.LambdaLR(fresh_optimizer, lambda _: 1.)
    fresh_optimizer, fresh_scheduler, step, status = FSDPCheckpoint.try_load_train_state(
        str(root / '0000001'), fresh_optimizer, fresh_scheduler, config)
    assert step == 2 and status == {'rank': rank} and fresh_scheduler.last_epoch == 2
    for first, second in zip(optimizer.state.values(), fresh_optimizer.state.values()):
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(first[key], second[key])

    # Inject a writer failure on the last writer rank. All ranks must fail
    # together, leaving the previous complete checkpoint resumable.
    original_save = torch.save
    def broken_save(state, path, *a, **kw):
        if rank == shards - 1 and Path(path).name.startswith('optimizer.'):
            raise OSError('simulated shard writer failure')
        return original_save(state, path, *a, **kw)
    torch.save = broken_save
    try:
        try:
            FSDPCheckpoint.fsdp_save_ckpt(str(root), 2, model, ema, optimizer, scheduler,
                [{'rank': r} for r in range(world)], logger, config,
                metadata={'method': method, 'model_path': str(source)})
        except CheckpointIOError as exc:
            assert 'simulated shard writer failure' in str(exc)
        else:
            raise AssertionError('Save failure was not propagated')
    finally:
        torch.save = original_save
    assert [p.name for p in complete_checkpoints(root)] == ['0000001']
    assert not list(root.glob('.*.incomplete-*'))
    if rank == 0:
        print('PASS: streamed weights/buffers, EMA copy/independent restore, native optimizer restore, latest-only retention and distributed save failure recovery', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
