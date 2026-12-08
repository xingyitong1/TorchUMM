"""Deterministic loader continuation and DDP checkpoint I/O."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


class DataStream:
    def __init__(self, loader):
        self.loader = loader
        self.epoch = self.offset = 0
        self.iterator = None

    def _start(self):
        self.loader.sampler.set_epoch(self.epoch)
        self.loader.dataset.epoch = self.epoch
        self.iterator = iter(self.loader)

    def next(self):
        if self.iterator is None:
            self._start()
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.epoch += 1
            self.offset = 0
            self._start()
            batch = next(self.iterator)
        self.offset += 1
        return batch

    def state_dict(self):
        return {"epoch": self.epoch, "offset": self.offset}

    def load_state_dict(self, state):
        self.epoch, self.offset = state["epoch"], state["offset"]
        self._start()
        for _ in range(self.offset):
            next(self.iterator)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def barrier():
    if dist.is_initialized():
        dist.barrier()


def save_checkpoint(directory, step, model, processor, optimizer, scheduler, streams, ema, args):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    path = Path(directory) / f"step-{step:07d}"
    if rank == 0:
        path.mkdir(parents=True, exist_ok=False)
    barrier()
    torch.save({"rng": rng_state(), "streams": {k: v.state_dict() for k, v in streams.items()}},
               path / f"rank-{rank}.pt")
    if rank == 0:
        model.save_pretrained(path)
        processor.save_pretrained(path)
        torch.save({"step": step, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "ema": ema, "world_size": world,
                    "args": args}, path / "trainer.pt")
        (path / "training_args.json").write_text(json.dumps(args, indent=2))
        if ema is not None:
            # Inference-only EMA export, with native key names and no wrapper prefix.
            state = {k: ema.get(k, v).detach().cpu() for k, v in model.state_dict().items()}
            model.save_pretrained(path / "ema", state_dict=state)
            processor.save_pretrained(path / "ema")
    barrier()
    if rank == 0:
        (path / "complete.json").write_text(json.dumps({"step": step, "world_size": world}))
    barrier()
    return path


def load_training_state(path, optimizer, scheduler, streams, ema, device, args):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    state = torch.load(Path(path) / "trainer.pt", map_location="cpu", weights_only=False)
    if state["world_size"] != world:
        raise ValueError("Exact resume needs the original world size; use model_path for weight-only fine-tuning.")
    # Catch silent changes to the objective, optimizer, data order or LR schedule.
    mutable = {"resume_from", "model_path", "output_dir", "save_every", "log_every", "num_workers"}
    # Checkpoints predating this memory/communication option used no_sync.
    state["args"].setdefault("sync_each_microbatch", False)
    state["args"].setdefault("deterministic", False)
    changed = [k for k, v in args.items() if k not in mutable and state["args"].get(k) != v]
    if changed:
        raise ValueError(f"Resume configuration changed: {changed}. Use model_path for a new run.")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if ema is not None:
        if state["ema"] is None:
            raise ValueError("Resume checkpoint has no EMA state.")
        if ema.keys() != state["ema"].keys():
            raise ValueError("Resume checkpoint EMA parameters differ from the model.")
        # Copy into existing storage; building a second device-side EMA dict
        # temporarily costs another full FP32 model during full-size resume.
        for name, value in state["ema"].items():
            ema[name].copy_(value)
    rank_state = torch.load(Path(path) / f"rank-{rank}.pt", map_location="cpu", weights_only=False)
    for key, stream in streams.items():
        stream.load_state_dict(rank_state["streams"][key])
    restore_rng(rank_state["rng"])
    return state["step"]
