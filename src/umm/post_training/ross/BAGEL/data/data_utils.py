# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0


import math
import random
from PIL import Image

import torch


_ROSS_VIT_MODE_PREFIX = "ross_vit:"
_ROSS_NOISE_MODE_PREFIX = "ross_noise:"


def _parse_attn_mode(attn_mode):
    if not isinstance(attn_mode, str):
        raise ValueError(f"Unsupported attention mode: {attn_mode!r}")

    for prefix, kind in (
        (_ROSS_VIT_MODE_PREFIX, "ross_vit"),
        (_ROSS_NOISE_MODE_PREFIX, "ross_noise"),
    ):
        if attn_mode.startswith(prefix):
            try:
                return kind, int(attn_mode[len(prefix):])
            except ValueError as exc:
                raise ValueError(f"Invalid ROSS attention mode: {attn_mode!r}") from exc

    if attn_mode not in {"causal", "full", "noise"}:
        raise ValueError(f"Unsupported attention mode: {attn_mode!r}")
    return attn_mode, None


def _base_attn_mode(kind):
    if kind == "ross_vit":
        return "full"
    if kind == "ross_noise":
        return "noise"
    return kind


def create_sparse_mask(document_lens, split_lens, attn_modes, device):
    full_and_noise_tmp, noise_tmp = [], []
    segment_tmp, ross_kind_tmp, ross_image_tmp = [], [], []
    ross_vit_ids, ross_noise_ids = set(), set()

    for i, (length, attn_mode) in enumerate(zip(split_lens, attn_modes)):
        kind, image_id = _parse_attn_mode(attn_mode)
        base_mode = _base_attn_mode(kind)
        full_and_noise_tmp.extend([i if base_mode in ['full', 'noise'] else -1] * length)
        noise_tmp.extend([i if base_mode == 'noise' else -1] * length)
        segment_tmp.extend([i] * length)
        ross_kind_tmp.extend([1 if kind == 'ross_vit' else 2 if kind == 'ross_noise' else 0] * length)
        ross_image_tmp.extend([image_id if image_id is not None else -1] * length)
        if kind == 'ross_vit':
            ross_vit_ids.add(image_id)
        elif kind == 'ross_noise':
            ross_noise_ids.add(image_id)

    missing_vit_ids = ross_noise_ids - ross_vit_ids
    if missing_vit_ids:
        raise ValueError(f"ROSS noisy latents have no paired ViT block: {sorted(missing_vit_ids)}")

    full_and_noise_seq_id = torch.tensor(full_and_noise_tmp, device=device)
    noise_seq_id = torch.tensor(noise_tmp, device=device)
    segment_id = torch.tensor(segment_tmp, device=device)
    ross_kind = torch.tensor(ross_kind_tmp, device=device)
    ross_image_id = torch.tensor(ross_image_tmp, device=device)
    document_id = torch.cat([
        torch.full((length,), i, device=device)
        for i, length in enumerate(document_lens, start=1)
    ])

    def sparse_mask(b, h, q_idx, kv_idx):
        causal_or_full = (q_idx >= kv_idx) | (
            (full_and_noise_seq_id[q_idx] == full_and_noise_seq_id[kv_idx])
            & (full_and_noise_seq_id[q_idx] >= 0)
        )
        is_ross_noise = ross_kind[q_idx] == 2
        ross_visible = (
            ((ross_kind[kv_idx] == 1) & (ross_image_id[q_idx] == ross_image_id[kv_idx]))
            | (segment_id[q_idx] == segment_id[kv_idx])
        )
        visible = ((~is_ross_noise) & causal_or_full) | (is_ross_noise & ross_visible)
        no_cross_noise = ~(
            (noise_seq_id[kv_idx] >= 0) & (noise_seq_id[q_idx] != noise_seq_id[kv_idx])
        )
        return visible & no_cross_noise & (document_id[q_idx] == document_id[kv_idx])

    return sparse_mask


def patchify(image, patch_size):
    p = patch_size
    c, h, w = image.shape
    assert h % p == 0 and w % p == 0
    image = image.reshape(c, h // p, p, w // p, p)
    image = torch.einsum("chpwq->hwpqc", image)
    image = image.reshape(-1, p**2 * c)
    return image


def get_flattened_position_ids_extrapolate(img_h, img_w, patch_size, max_num_patches_per_side):
    num_patches_h, num_patches_w = img_h // patch_size, img_w // patch_size
    coords_h = torch.arange(0, num_patches_h)
    coords_w = torch.arange(0, num_patches_w)
    pos_ids = (coords_h[:, None] * max_num_patches_per_side + coords_w).flatten()
    return pos_ids


def get_flattened_position_ids_interpolate(img_h, img_w, patch_size, max_num_patches_per_side):
    num_patches_h, num_patches_w = img_h // patch_size, img_w // patch_size
    boundaries = torch.arange(1 / max_num_patches_per_side, 1.0, 1 / max_num_patches_per_side)
    fractional_coords_h = torch.arange(0, 1 - 1e-6, 1 / num_patches_h)
    fractional_coords_w = torch.arange(0, 1 - 1e-6, 1 / num_patches_w)
    bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
    bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)
    pos_ids = (bucket_coords_h[:, None] * max_num_patches_per_side + bucket_coords_w).flatten()
    return pos_ids


def prepare_attention_mask_per_sample(split_lens, attn_modes, device="cpu"):
    """
    nested_split_lens: A list of N lists of ints. Each int indicates the length of a split within 
        a sample, where each sample contains multiple splits with different attn modes.
    nested_attn_modes: whether to use full attn in each split.
    """
    sample_len = sum(split_lens)
    attention_mask = torch.zeros((sample_len, sample_len), dtype=torch.bool, device=device)

    csum = 0
    ross_vit_ranges, ross_noise_ranges = {}, []
    parsed_modes = []
    for s, attn_mode in zip(split_lens, attn_modes):
        kind, image_id = _parse_attn_mode(attn_mode)
        base_mode = _base_attn_mode(kind)
        parsed_modes.append(base_mode)
        if kind == 'ross_vit':
            if image_id in ross_vit_ranges:
                raise ValueError(f"ROSS ViT block is duplicated for image {image_id}")
            ross_vit_ranges[image_id] = (csum, csum + s)
        elif kind == 'ross_noise':
            ross_noise_ranges.append((csum, csum + s, image_id))

        if base_mode == "causal":
            attention_mask[csum:csum + s, csum:csum + s] = torch.ones((s, s), device=device).tril()
            attention_mask[csum:csum + s, :csum] = 1
        else:
            attention_mask[csum:csum + s, csum:csum + s] = torch.ones((s, s))
            attention_mask[csum:csum + s, :csum] = 1
        csum += s

    csum = 0
    for s, attn_mode in zip(split_lens, parsed_modes):
        if attn_mode == "noise":
            attention_mask[:, csum : csum + s] = torch.zeros((sample_len, s))
            attention_mask[csum : csum + s, csum : csum + s] = torch.ones((s, s))
        csum += s

    for noise_start, noise_end, image_id in ross_noise_ranges:
        if image_id not in ross_vit_ranges:
            raise ValueError(f"ROSS noisy latent has no paired ViT block for image {image_id}")
        vit_start, vit_end = ross_vit_ranges[image_id]
        attention_mask[noise_start:noise_end, :] = 0
        attention_mask[:, noise_start:noise_end] = 0
        attention_mask[noise_start:noise_end, vit_start:vit_end] = 1
        attention_mask[noise_start:noise_end, noise_start:noise_end] = 1

    attention_mask = torch.zeros_like(attention_mask, dtype=torch.float).masked_fill_(
        ~attention_mask, float("-inf")
    )

    return attention_mask


def split_integer_exp_decay(S, ng_sample_decay=1.0):
    if ng_sample_decay == 1.0:
        N = random.randint(1, S)
    else:
        base = (1 - ng_sample_decay) / (1 - math.pow(ng_sample_decay, S))
        p = [base * math.pow(ng_sample_decay, i) for i in range(S)]
        N = random.choices(list(range(1, S + 1)), p, k=1)[0]
    cumsum = [0] + sorted(random.sample(range(1, S), N - 1)) + [S]
    result = [cumsum[i+1] - cumsum[i] for i in range(len(cumsum) - 1)]
    return result, cumsum


def pil_img2rgb(image):
    if image.mode == "RGBA" or image.info.get("transparency", None) is not None:
        image = image.convert("RGBA")
        white = Image.new(mode="RGB", size=image.size, color=(255, 255, 255))
        white.paste(image, mask=image.split()[3])
        image = white
    else:
        image = image.convert("RGB")

    return image


def add_special_tokens(tokenizer):
    all_special_tokens = []
    for k, v in tokenizer.special_tokens_map.items():
        if isinstance(v, str):
            all_special_tokens.append(v)
        elif isinstance(v, list):
            all_special_tokens += v

    new_tokens = []

    if '<|im_start|>' not in all_special_tokens:
        new_tokens.append('<|im_start|>')

    if '<|im_end|>' not in all_special_tokens:
        new_tokens.append('<|im_end|>')

    if '<|vision_start|>' not in all_special_tokens:
        new_tokens.append('<|vision_start|>')

    if '<|vision_end|>' not in all_special_tokens:
        new_tokens.append('<|vision_end|>')

    num_new_tokens = tokenizer.add_tokens(new_tokens)
    bos_token_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
    eos_token_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    start_of_image = tokenizer.convert_tokens_to_ids('<|vision_start|>')
    end_of_image = tokenizer.convert_tokens_to_ids('<|vision_end|>')

    new_token_ids = dict(
        bos_token_id=bos_token_id, 
        eos_token_id=eos_token_id, 
        start_of_image=start_of_image, 
        end_of_image=end_of_image, 
    )

    return tokenizer, new_token_ids, num_new_tokens


def len2weight(x, loss_reduction='square'):
    if x == 0:
        return x
    if loss_reduction == 'token':
        return 1
    if loss_reduction == 'sample':
        return 1 / x
    if loss_reduction == 'square':
        return 1 / (x ** 0.5)
    raise NotImplementedError(loss_reduction)
