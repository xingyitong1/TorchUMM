"""FSDP setup and sharded checkpoints shared by reciprocal backbones."""

import functools
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl


def wrap_fsdp(model, block_types, device, *, checkpoint_activations=True, shard_size=None):
    strategy = ShardingStrategy.FULL_SHARD
    mesh = None
    if shard_size is not None:
        from torch.distributed.device_mesh import init_device_mesh
        world = dist.get_world_size()
        if world % shard_size:
            raise ValueError("world_size must be divisible by shard_size")
        strategy = ShardingStrategy.HYBRID_SHARD
        mesh = init_device_mesh("cuda", (world // shard_size, shard_size), mesh_dim_names=("replicate", "shard"))

    def materialize(module):
        # Real buffers (e.g. RoPE frequencies) must survive meta initialization.
        for name, parameter in module.named_parameters(recurse=False):
            if parameter.is_meta:
                setattr(module, name, torch.nn.Parameter(torch.empty_like(parameter, device=device), requires_grad=parameter.requires_grad))

    wrapped = FSDP(
        model, auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=set(block_types)),
        param_init_fn=materialize, device_id=device, sync_module_states=True,
        use_orig_params=True, sharding_strategy=strategy, device_mesh=mesh,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16),
        limit_all_gathers=True,
    )
    if checkpoint_activations:
        apply_activation_checkpointing(
            wrapped, check_fn=lambda m: isinstance(m, block_types),
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        )
    return wrapped


def save_checkpoint(path, model, optimizer, scheduler, *, step, config, loader_states):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model_state, optim_state = get_state_dict(model, optimizer, options=StateDictOptions(cpu_offload=True))
    dcp.save({"model": model_state, "optimizer": optim_state}, checkpoint_id=path / "shards")
    torch.save({"cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "loaders": loader_states},
               path / f"rank-{dist.get_rank()}.pt")
    if dist.get_rank() == 0:
        torch.save(scheduler.state_dict(), path / "scheduler.pt")
        (path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    dist.barrier()
    if dist.get_rank() == 0:
        (path / "complete.json").write_text(json.dumps({"step": step, "world_size": dist.get_world_size()}))
    dist.barrier()


def load_checkpoint(path, model, optimizer, scheduler):
    path = Path(path)
    metadata = json.loads((path / "complete.json").read_text())
    model_state, optim_state = get_state_dict(model, optimizer)
    state = {"model": model_state, "optimizer": optim_state}
    dcp.load(state, checkpoint_id=path / "shards")
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    scheduler.load_state_dict(torch.load(path / "scheduler.pt", map_location="cpu", weights_only=True))
    # Sharded model/optimizer can reshard to a different world size. Exact sample
    # and RNG continuation is available when the original world size is used.
    rank_state = None
    if metadata["world_size"] == dist.get_world_size():
        rank_state = torch.load(path / f"rank-{dist.get_rank()}.pt", map_location="cpu", weights_only=True)
    return metadata["step"], rank_state
