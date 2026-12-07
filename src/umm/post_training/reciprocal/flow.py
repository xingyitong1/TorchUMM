"""Joint rectified flow, using BAGEL's convention: 0 = data, 1 = noise.

The semantic-first path follows SFD (arXiv:2512.04926, equations 12–14),
with its time direction reversed. Each stream is integrated with its own dt.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class JointSchedule:
    semantic_offset: float = 0.0
    timestep_shift: float = 1.0

    def __post_init__(self):
        if not 0 <= self.semantic_offset <= 1:
            raise ValueError("semantic_offset must be in [0, 1]")
        if self.timestep_shift <= 0:
            raise ValueError("timestep_shift must be positive")

    def times(self, progress: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map data-to-noise progress to (semantic time, image time)."""
        extended = progress * (1 + self.semantic_offset)
        semantic = (extended - self.semantic_offset).clamp(0, 1)
        image = extended.clamp(0, 1)
        shift = self.timestep_shift
        return tuple(shift * t / (1 + (shift - 1) * t) for t in (semantic, image))

    def sample(self, batch_size, *, device, distribution, generator=None):
        if distribution == "logit_normal":
            progress = torch.randn(batch_size, device=device, generator=generator).sigmoid()
        elif distribution == "uniform":
            progress = torch.rand(batch_size, device=device, generator=generator)
        else:
            raise ValueError(f"Unknown timestep distribution: {distribution}")
        return self.times(progress)

    def grid(self, steps, *, device):
        if steps < 1:
            raise ValueError("steps must be positive")
        return self.times(torch.linspace(1, 0, steps + 1, device=device))


def corrupt(clean, time, *, noise=None, generator=None):
    """Return x_t and the data-to-noise velocity. Leading dimensions broadcast."""
    if noise is None:
        noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=generator)
    time = time.reshape(*time.shape, *((1,) * (clean.ndim - time.ndim)))
    return (1 - time) * clean + time * noise, noise - clean


@torch.no_grad()
def sample_joint(velocity_fn, semantic, image, schedule, *, steps, solver="euler"):
    """Integrate two noise states; velocity_fn(s, z, t_s, t_z) returns (v_s, v_z).

    Endpoints and held streams are handled by their actual time differences,
    including steps crossing the semantic-first schedule's phase boundaries.
    """
    if solver not in ("euler", "heun"):
        raise ValueError("solver must be 'euler' or 'heun'")
    semantic_times, image_times = schedule.grid(steps, device=image.device)
    for i in range(steps):
        ts, tz = semantic_times[i], image_times[i]
        next_ts, next_tz = semantic_times[i + 1], image_times[i + 1]
        ds, dz = next_ts - ts, next_tz - tz
        vs, vz = velocity_fn(semantic, image, ts, tz)
        next_s, next_z = semantic + ds * vs, image + dz * vz
        if solver == "heun" and i < steps - 1:
            vs2, vz2 = velocity_fn(next_s, next_z, next_ts, next_tz)
            next_s = semantic + ds * (vs + vs2) / 2
            next_z = image + dz * (vz + vz2) / 2
        semantic, image = next_s, next_z
    return semantic, image
