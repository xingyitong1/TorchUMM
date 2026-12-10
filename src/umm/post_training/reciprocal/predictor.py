"""RepFlow-style timestep-conditioned masked feature predictor (Appendix C.2)."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention

from .attention import packed_attention_mask

_flex_attention = torch.compile(flex_attention)


def sincos(values, width, *, max_period=10000):
    if width % 2:
        raise ValueError("Sinusoidal embedding width must be even")
    frequencies = torch.exp(-math.log(max_period) * torch.arange(width // 2, device=values.device).float() / (width // 2))
    angles = values.float()[..., None] * frequencies
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def spatial_embedding(height, width, channels, device):
    if channels % 4:
        raise ValueError("2-D positional embedding width must be divisible by four")
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    return torch.cat([sincos(y.flatten(), channels // 2), sincos(x.flatten(), channels // 2)], dim=-1)


class PredictorBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, x, mask):
        n, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(n, 3, self.heads, width // self.heads).permute(1, 2, 0, 3).unbind(0)
        if torch.is_tensor(mask):
            h = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask)
        else:
            padding = (-n) % 128
            q, k, v = [F.pad(item, (0, 0, 0, padding)) for item in (q, k, v)]
            h = _flex_attention(q[None], k[None], v[None], block_mask=mask)
        x = x + self.proj(h[0, :, :n].transpose(0, 1).reshape(n, width))
        return x + self.mlp(self.norm2(x))


class MaskedPredictor(nn.Module):
    def __init__(self, input_dim, target_dim, *, width=1024, depth=10, heads=16):
        super().__init__()
        if width % heads or width % 4 or depth < 1:
            raise ValueError("Predictor width must divide heads and four, and depth must be positive")
        self.width = width
        self.input_proj = nn.Linear(input_dim, width)
        self.blocks = nn.ModuleList([PredictorBlock(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, target_dim)

    def forward(self, visible, visible_indexes, grids, times, *, backend="flex"):
        """visible_indexes index each image's original flattened spatial grid.

        Only visible final UMM states enter this head. No clean hidden patches,
        generator noise or teacher states are supplied as predictor inputs.
        """
        parts, masked = [], []
        offset = 0
        for states, indexes, (h, w), time in zip(visible, visible_indexes, grids, times):
            projected = self.input_proj(states)
            if time.numel() == 2:
                # Distinct stream times are needed during semantic-first phases.
                condition = torch.cat([sincos(t.reshape(1), self.width // 2) for t in time], -1)
            else:
                condition = sincos(time.reshape(1), self.width)
            tokens = condition.to(projected.dtype).expand(h * w, -1).clone()
            tokens[indexes] = projected
            tokens = tokens + spatial_embedding(h, w, self.width, states.device).to(tokens.dtype)
            is_masked = torch.ones(h * w, dtype=torch.bool, device=states.device)
            is_masked[indexes] = False
            masked.append(is_masked.nonzero(as_tuple=True)[0] + offset)
            parts.append(tokens)
            offset += h * w
        lengths = [h * w for h, w in grids]
        x = torch.cat(parts)
        if backend == "flex":
            padded_lengths = lengths + [(-len(x)) % 128] if len(x) % 128 else lengths
            mask = packed_attention_mask(padded_lengths, padded_lengths, ["full"] * len(padded_lengths), device=x.device)
        elif backend == "sdpa":
            ids = torch.repeat_interleave(torch.arange(len(lengths), device=x.device), torch.tensor(lengths, device=x.device))
            mask = ids[:, None] == ids[None, :]
        else:
            raise ValueError(f"Unknown predictor attention backend: {backend}")
        for block in self.blocks:
            x = block(x, mask)
        masked = torch.cat(masked)
        return self.output_proj(self.norm(x[masked])), masked


def visible_patch_indexes(length, mask_ratio, device):
    if not 0 < mask_ratio < 1 or length < 2:
        raise ValueError("Masked prediction needs at least two patches and mask_ratio in (0, 1)")
    keep = max(1, min(length - 1, int(length * (1 - mask_ratio))))
    return torch.randperm(length, device=device)[:keep].sort().values


def resize_teacher(states, source_grid, target_grid):
    """Resize generator VAE-token states onto the student ViT spatial grid.

    target_grid supplies spatial dimensions only, never SigLIP feature values.
    """
    states = states.detach().float()
    if tuple(source_grid) != tuple(target_grid):
        h, w = source_grid
        states = F.interpolate(states.T.reshape(1, -1, h, w), size=target_grid, mode="bilinear", align_corners=False)[0].flatten(1).T
    return F.layer_norm(states, (states.shape[-1],))
