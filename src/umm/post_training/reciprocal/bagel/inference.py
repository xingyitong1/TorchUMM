"""Joint noise-to-image sampling; no reference image or clean semantic input."""

import torch
from PIL import Image

from ..flow import JointSchedule, sample_joint
from .data import position_ids


@torch.no_grad()
def generate(model, vae, tokenizer, prompt, *, height=512, width=512, vit_edge=448,
             steps=50, cfg_scale=4.0, solver="euler", seed=42, timestep_shift=None):
    device = next(model.parameters()).device
    stride = model.latent_downsample
    if height % stride or width % stride or min(height, width) < stride:
        raise ValueError(f"Image dimensions must be positive multiples of {stride}")
    zg = height // stride, width // stride
    sg = tuple(max(1, round(n / max(height, width) * vit_edge / model.vit_patch_size)) for n in (height, width))
    generator = torch.Generator(device=device).manual_seed(seed)
    semantic = torch.randn(sg[0] * sg[1], model.hidden_size, generator=generator, device=device)
    latent = torch.randn(zg[0] * zg[1], model.patch_latent_dim, generator=generator, device=device)
    captions = [tokenizer.encode(prompt, add_special_tokens=False)]
    if cfg_scale != 1:
        captions.append([])
    count = len(captions)
    batch = dict(captions=captions, vit_grids=[sg] * count, latent_grids=[zg] * count,
                 vit_positions=[position_ids(sg, model.vit_max_num_patch_per_side).to(device)] * count,
                 latent_positions=[position_ids(zg, model.max_latent_size).to(device)] * count)

    def velocity(s, z, ts, tz):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vs, vz, _ = model.joint_velocity(batch, [s] * count, [z] * count, ts.expand(count), tz.expand(count))
        if count == 1:
            return vs[0].float(), vz[0].float()
        return (vs[1].float() + cfg_scale * (vs[0].float() - vs[1].float()),
                vz[1].float() + cfg_scale * (vz[0].float() - vz[1].float()))

    shift = model.method.timestep_shift if timestep_shift is None else timestep_shift
    schedule = JointSchedule(model.method.semantic_offset, shift)
    _, latent = sample_joint(velocity, semantic, latent, schedule, steps=steps, solver=solver)
    p, c = model.latent_patch_size, model.latent_channel
    latent = latent.reshape(*zg, p, p, c).permute(4, 0, 2, 1, 3).reshape(1, c, zg[0] * p, zg[1] * p)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pixels = vae.decode(latent)
    array = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array)
