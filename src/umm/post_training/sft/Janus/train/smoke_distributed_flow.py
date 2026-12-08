"""Compare actual DDP branch/accumulation gradients to a single-model reference."""
import copy
import os
import argparse
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from test_flow import tiny_config, MultiModalityCausalLM


def inputs(rank, micro, device):
    generator = torch.Generator(device=device).manual_seed(1000 + rank * 10 + micro)
    def randn(*shape):
        return torch.randn(*shape, generator=generator, device=device)
    gen = dict(task="generation", input_ids=torch.tensor([[1, 2, 3]], device=device),
               attention_mask=torch.ones(1, 3, dtype=torch.long, device=device),
               latents=randn(1, 4, 4, 4), noise=randn(1, 4, 4, 4),
               timesteps=torch.tensor([0.4], device=device), repa_pixel_values=randn(1, 3, 32, 32))
    # Unequal valid token counts across ranks expose mean-of-rank-means bugs.
    ids = torch.tensor([[1, 0, 0, 0, 0, 0, 2] + [3] * (rank + 2)], device=device)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 1:6] = True
    labels = torch.full_like(ids, -100)
    labels[:, 7:] = ids[:, 7:]
    und = dict(task="understanding", input_ids=ids, attention_mask=torch.ones_like(ids),
               pixel_values=randn(1, 1, 3, 32, 32), images_seq_mask=mask,
               images_emb_mask=torch.ones(1, 1, 5, dtype=torch.bool, device=device), labels=labels)
    if (rank + micro) % 2:
        # Vision can be used by an earlier no_sync microbatch and unused by
        # the last one; text-only examples must not lose its accumulated grads.
        und["images_seq_mask"].zero_()
        und["images_emb_mask"].zero_()
    return gen, und


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sync-each-microbatch", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl")
    torch.manual_seed(42)
    model = MultiModalityCausalLM(tiny_config()).to(device).train()
    model.enable_repa(1)
    model.repa_head.to(device)
    model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.vision_und_enc_model.vision_tower.set_grad_checkpointing(True)
    reference = copy.deepcopy(model) if rank == 0 else None
    wrapped = DDP(model, device_ids=[local_rank], find_unused_parameters=True, gradient_as_bucket_view=True)
    accumulation = 2
    total_gen = world * accumulation
    total_ce = sum(r + 2 for r in range(world)) * accumulation
    for task_index in (0, 1):
        for micro in range(accumulation):
            with wrapped.no_sync() if not args.sync_each_microbatch and micro + 1 < accumulation else nullcontext():
                out = wrapped(**inputs(rank, micro, device)[task_index])
                loss = ((out["flow_sum"] + out["repa_sum"]) / total_gen if task_index == 0 else out["ce_sum"] / total_ce)
                (loss * world).backward()
    if rank == 0:
        for source_rank in range(world):
            for task_index in (0, 1):
                for micro in range(accumulation):
                    out = reference(**inputs(source_rank, micro, device)[task_index])
                    loss = ((out["flow_sum"] + out["repa_sum"]) / total_gen if task_index == 0 else out["ce_sum"] / total_ce)
                    loss.backward()
        ref_params = dict(reference.named_parameters())
        checked = 0
        for name, param in model.named_parameters():
            expected = ref_params[name].grad
            assert (param.grad is None) == (expected is None), name
            if expected is not None:
                torch.testing.assert_close(param.grad, expected, rtol=2e-4, atol=3e-6, msg=name)
                checked += 1
        print(f"PASS: {world} ranks, 2 branches, 2 accumulation microbatches, sync_each_microbatch={args.sync_each_microbatch}, mixed image/text-only inputs, unequal answer counts, {checked} gradient tensors.", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
