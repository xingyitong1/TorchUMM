"""Packed block-causal masks without allocating a dense sequence-square tensor."""

import torch
from torch.nn.attention.flex_attention import create_block_mask


def flex_kernel_options(query):
    """Fit 128-dim BAGEL backward tiles into SM86's 99 KiB shared memory.

    PyTorch 2.5 picks A100 tiles for all Ampere GPUs; those require 128 KiB.
    Keep native defaults on A100/H100 and for other head dimensions.
    """
    if query.shape[-1] == 128 and torch.cuda.get_device_capability(query.device) == (8, 6):
        return dict(BLOCK_M1=32, BLOCK_N1=64, BLOCK_M2=64, BLOCK_N2=32)
    return {}


def block_causal_rule(sample_lens, split_lens, modes, *, device):
    """Text is causal; visual blocks are bidirectional and see earlier blocks.

    For generation, splits are text, semantic, VAE. Semantic keys remain
    visible to VAE queries. Samples in a pack never attend to one another.
    """
    if sum(sample_lens) != sum(split_lens) or len(split_lens) != len(modes):
        raise ValueError("Sample and attention split lengths must match")
    if any(n <= 0 for n in (*sample_lens, *split_lens)):
        raise ValueError("Attention segments must have positive length")
    if any(mode not in ("causal", "full") for mode in modes):
        raise ValueError("Attention modes must be 'causal' or 'full'")
    # A split crossing samples would accidentally grant bidirectional text attention.
    sample_ends = set(torch.tensor(sample_lens).cumsum(0).tolist())
    split_ends = set(torch.tensor(split_lens).cumsum(0).tolist())
    if not sample_ends <= split_ends:
        raise ValueError("An attention block crosses a sample boundary")
    lengths = torch.tensor(sample_lens, device=device)
    splits = torch.tensor(split_lens, device=device)
    length = sum(sample_lens)
    samples = torch.repeat_interleave(torch.arange(len(sample_lens), device=device), lengths, output_size=length)
    blocks = torch.repeat_interleave(torch.arange(len(split_lens), device=device), splits, output_size=length)
    full = torch.repeat_interleave(torch.tensor([m == "full" for m in modes], device=device), splits, output_size=length)

    def rule(b, h, q, k):
        # FlexAttention also evaluates padded positions in the last tile.
        qi, ki = q.clamp(max=length - 1), k.clamp(max=length - 1)
        same_block = (blocks[qi] == blocks[ki]) & full[qi]
        return (q < length) & (k < length) & (samples[qi] == samples[ki]) & ((q >= k) | same_block)

    return rule


def packed_attention_mask(sample_lens, split_lens, modes, *, device):
    rule = block_causal_rule(sample_lens, split_lens, modes, device=device)
    length = sum(sample_lens)
    return create_block_mask(rule, B=1, H=None, Q_LEN=length, KV_LEN=length, device=device, _compile=True)
