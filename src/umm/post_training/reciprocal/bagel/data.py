"""Image-caption JSONL and BAGEL/LLaVA conversation JSONL, packed at collation."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def image_tensor(image, max_edge, stride):
    """Both encoders see the same full field of view, at their native strides."""
    width, height = image.size
    scale = max_edge / max(width, height)
    size = tuple(max(stride, round(n * scale / stride) * stride) for n in (width, height))
    resized = image.resize(size, Image.Resampling.BICUBIC)
    return torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1).float().div_(127.5).sub_(1)


def patchify(image, patch):
    c, h, w = image.shape
    return image.reshape(c, h // patch, patch, w // patch, patch).permute(1, 3, 2, 4, 0).reshape(-1, patch * patch * c)


def position_ids(grid, max_side):
    h, w = grid
    if max(h, w) > max_side:
        raise ValueError(f"Grid {grid} exceeds the model's positional table ({max_side}); increase its configured size")
    return (torch.arange(h)[:, None] * max_side + torch.arange(w)[None]).flatten()


class JsonlImages(Dataset):
    """Keep byte offsets, not decoded images or the entire JSONL contents, in RAM."""

    def __init__(self, path, *, image_root=None, task, tokenizer, vit_edge=448, image_edge=512,
                 vit_patch=14, latent_stride=16, vit_max_side=70, latent_max_side=64):
        self.path = Path(path).resolve()
        self.image_root = Path(image_root).resolve() if image_root else self.path.parent
        self.task, self.tokenizer = task, tokenizer
        self.vit_edge, self.image_edge = vit_edge, image_edge
        self.vit_patch, self.latent_stride = vit_patch, latent_stride
        self.vit_max_side, self.latent_max_side = vit_max_side, latent_max_side
        self.offsets = []
        with self.path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f"Empty dataset: {self.path}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as f:
            f.seek(self.offsets[index])
            row = json.loads(f.readline())
        paths = row["image"] if isinstance(row["image"], list) else [row["image"]]
        if self.task == "generation" and len(paths) != 1:
            raise ValueError("A text-to-image training record must contain one target image")
        images = []
        for path in paths:
            with Image.open(self.image_root / path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        vit = [image_tensor(image, self.vit_edge, self.vit_patch) for image in images]
        grids = [(x.shape[1] // self.vit_patch, x.shape[2] // self.vit_patch) for x in vit]
        out = dict(vit_patches=[patchify(x, self.vit_patch) for x in vit], vit_grids=grids,
                   vit_positions=[position_ids(grid, self.vit_max_side) for grid in grids])
        if self.task == "generation":
            out["caption"] = self.tokenizer.encode(row["caption"], add_special_tokens=False)
            image = image_tensor(images[0], self.image_edge, self.latent_stride)
            grid = (image.shape[1] // self.latent_stride, image.shape[2] // self.latent_stride)
            out.update(image=image, latent_grid=grid, latent_position=position_ids(grid, self.latent_max_side))
        else:
            turns = []
            for turn in row["conversations"]:
                role = turn["from"]
                if role not in ("human", "gpt", "system"):
                    raise ValueError(f"Unknown conversation role: {role}")
                text = turn["value"].replace("<image>", "").strip()
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if ids:
                    turns.append((ids, role == "gpt"))
            if not any(supervise for _, supervise in turns):
                raise ValueError(f"VQA record {index} has no answer to supervise")
            out.update(turns=turns, image_count=len(images))
        return out


def collate_images(rows):
    batch = {key: [item for row in rows for item in row[key]]
             for key in ("vit_patches", "vit_grids", "vit_positions")}
    if "caption" in rows[0]:
        batch.update(captions=[row["caption"] for row in rows], images=[row["image"] for row in rows],
                     latent_grids=[row["latent_grid"] for row in rows],
                     latent_positions=[row["latent_position"] for row in rows])
    else:
        batch.update(turns=[row["turns"] for row in rows], image_counts=[row["image_count"] for row in rows])
    return batch


def to_device(batch, device):
    return {k: [x.to(device, non_blocking=True) if torch.is_tensor(x) else x for x in values]
            for k, values in batch.items()}


@torch.no_grad()
def encode_latents(vae, images, patch_size=2):
    # Group equal shapes: padding before convolution changes border features.
    groups = {}
    for i, image in enumerate(images):
        groups.setdefault(tuple(image.shape), []).append(i)
    latents = [None] * len(images)
    for indexes in groups.values():
        encoded = vae.encode(torch.stack([images[i] for i in indexes]))
        for i, latent in zip(indexes, encoded):
            latents[i] = patchify(latent, patch_size)
    return latents
