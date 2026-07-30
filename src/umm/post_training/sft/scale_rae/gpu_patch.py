"""Small GPU overlay for Scale-RAE's XLA-only image-loss preparation.

Scale-RAE's model itself runs on CUDA, but its published trainer routes the
query-image loss through an XLA-only custom kernel.  This module replaces that
kernel with ordinary differentiable ``torch.gather`` and prepares the same
query/target tensors for Phase-3 SFT.
"""

from __future__ import annotations

from typing import Any

import torch


IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200


def _gather_from_concat(
    input_embeds: torch.Tensor,
    image_embeds: torch.Tensor,
    token_indices: torch.Tensor,
) -> torch.Tensor:
    """GPU equivalent of Scale-RAE's XLA ``CustomKernel``."""
    combined = torch.cat((input_embeds, image_embeds), dim=1)
    return torch.gather(
        combined,
        1,
        token_indices.long().unsqueeze(-1).expand(-1, -1, combined.shape[-1]),
    )


def _prepare_gpu_inputs(
    self: Any,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    past_key_values: Any,
    labels: torch.Tensor | None,
    images: torch.Tensor | None = None,
    vision_token_indices: torch.Tensor | None = None,
    answer_img_mask: torch.Tensor | None = None,
    reverse_vti: torch.Tensor | None = None,
    answer_token_mask: torch.Tensor | None = None,
    image_embeds: torch.Tensor | None = None,
    images_gen: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    """Build query-image embeddings and diffusion targets without Torch-XLA.

    Phase-3 rows intentionally contain one image slot: it is an input feature
    for VQA or a target feature for assistant ``<image>`` generation.  The
    latter is replaced by the model's trained latent queries; its frozen visual
    features are used only as the diffusion target.
    """
    del vision_token_indices, reverse_vti, image_embeds, images_gen
    if labels is None or images is None or answer_img_mask is None or answer_token_mask is None:
        raise ValueError("Scale-RAE GPU SFT requires labels, images, and answer image masks.")

    model = self.get_model()
    towers = model.get_vision_tower_aux_list()
    if not towers:
        raise RuntimeError("The selected Scale-RAE checkpoint has no vision tower.")
    if len(towers) != 1:
        raise NotImplementedError("Phase-3 GPU SFT currently supports one Scale-RAE vision tower.")
    if getattr(model.config, "vision_loss_mode", None) not in {"query", "query-block"}:
        raise ValueError("Phase-3 GPU SFT requires a Stage-2 checkpoint with vision_loss_mode=query.")
    latent_queries = getattr(model, "latent_queries", None)
    if latent_queries is None:
        raise ValueError("The selected checkpoint has no latent queries for image generation SFT.")

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()
    answer_img_mask = answer_img_mask.bool()
    answer_token_mask = answer_token_mask.bool()
    batch_size = input_ids.shape[0]
    if answer_img_mask.shape != (batch_size, 1):
        raise ValueError("Phase-3 GPU SFT expects answer_img_mask with shape (batch, 1).")

    tower = towers[0]
    try:
        tower_dtype = next(tower.parameters()).dtype
    except StopIteration:
        tower_dtype = images.dtype
    with torch.no_grad():
        raw_features = self.encode_images([images.to(dtype=tower_dtype)])[0]
    raw_features = raw_features.to(device=input_ids.device)
    if raw_features.ndim != 3 or raw_features.shape[0] != batch_size:
        raise RuntimeError(f"Unexpected Scale-RAE vision features: {tuple(raw_features.shape)}")
    tokens_per_image = raw_features.shape[1]
    if latent_queries.shape[0] != tokens_per_image:
        raise RuntimeError(
            "Latent-query and vision feature lengths differ: "
            f"{latent_queries.shape[0]} vs {tokens_per_image}."
        )
    projected_features = model.mm_projector(raw_features)

    embed_tokens = model.embed_tokens
    embed_rows: list[torch.Tensor] = []
    label_rows: list[torch.Tensor] = []
    mask_rows: list[torch.Tensor] = []
    target_position_rows: list[torch.Tensor] = []
    for batch_index in range(batch_size):
        valid = attention_mask[batch_index]
        ids = input_ids[batch_index, valid]
        row_labels = labels[batch_index, valid]
        answer_mask = answer_token_mask[batch_index, valid]
        placeholders = torch.where(ids.eq(IMAGE_TOKEN_INDEX))[0]
        if placeholders.numel() > 1:
            raise ValueError("Phase-3 GPU SFT supports at most one <image> token per row.")
        is_generation = bool(answer_img_mask[batch_index, 0].item())
        if is_generation != bool(answer_mask.any().item()):
            raise ValueError("Generation label mask and assistant <image> token disagree.")

        parts: list[torch.Tensor] = []
        label_parts: list[torch.Tensor] = []
        target_positions = torch.arange(tokens_per_image, device=ids.device)
        cursor = 0
        if placeholders.numel():
            position = int(placeholders.item())
            text_ids = torch.cat((ids[:position], ids[position + 1:]))
            text_embeddings = embed_tokens(text_ids)
            left_length = position
            parts.append(text_embeddings[:left_length])
            label_parts.append(row_labels[:position])
            if is_generation:
                image_embeddings = latent_queries.to(dtype=text_embeddings.dtype)
                target_positions = torch.arange(
                    left_length,
                    left_length + tokens_per_image,
                    device=ids.device,
                )
            else:
                image_embeddings = projected_features[batch_index]
            parts.append(image_embeddings)
            label_parts.append(torch.full(
                (tokens_per_image,), IGNORE_INDEX, device=ids.device, dtype=row_labels.dtype
            ))
            parts.append(text_embeddings[left_length:])
            label_parts.append(row_labels[position + 1:])
        else:
            if is_generation:
                raise ValueError("Generation rows need one assistant <image> token.")
            parts.append(embed_tokens(ids))
            label_parts.append(row_labels)
        embeddings = torch.cat(parts, dim=0)
        target_labels = torch.cat(label_parts, dim=0)
        embed_rows.append(embeddings)
        label_rows.append(target_labels)
        mask_rows.append(torch.ones(embeddings.shape[0], dtype=torch.bool, device=ids.device))
        target_position_rows.append(target_positions)

    max_length = max(row.shape[0] for row in embed_rows)
    hidden_size = embed_rows[0].shape[-1]
    input_embeds = projected_features.new_zeros((batch_size, max_length, hidden_size))
    padded_labels = torch.full(
        (batch_size, max_length), IGNORE_INDEX, dtype=labels.dtype, device=input_ids.device
    )
    padded_attention = torch.zeros((batch_size, max_length), dtype=torch.bool, device=input_ids.device)
    gpu_reverse_vti = torch.arange(tokens_per_image, device=input_ids.device).repeat(batch_size, 1)
    for batch_index, (embeddings, row_labels, row_mask, positions) in enumerate(
        zip(embed_rows, label_rows, mask_rows, target_position_rows)
    ):
        length = embeddings.shape[0]
        input_embeds[batch_index, :length] = embeddings
        padded_labels[batch_index, :length] = row_labels
        padded_attention[batch_index, :length] = row_mask
        if answer_img_mask[batch_index, 0]:
            gpu_reverse_vti[batch_index] = tokens_per_image + positions

    extra_mm_outputs = (
        projected_features,
        gpu_reverse_vti,
        answer_img_mask,
        raw_features.detach(),
    )
    return (
        None,
        position_ids,
        padded_attention,
        past_key_values,
        input_embeds,
        padded_labels,
        None,
        None,
        None,
        extra_mm_outputs,
    )


def install_gpu_sft_patch() -> None:
    """Install the CUDA-only overlay after importing the external Scale-RAE package."""
    import scale_rae.model.language_model.scale_rae_qwen2 as qwen_module
    import scale_rae.model.scale_rae_arch as arch_module

    if getattr(arch_module, "_torchumm_gpu_sft_patch", False):
        return
    arch_module.ScaleRAEMetaForCausalLM.prepare_inputs_labels_for_multimodal = _prepare_gpu_inputs
    arch_module.apply_custom_kernel = _gather_from_concat
    qwen_module.apply_custom_kernel = _gather_from_concat
    arch_module._torchumm_gpu_sft_patch = True
