from __future__ import annotations

from torch import nn


_GENERATION_PARAMETER_MARKERS = (
    "moe_gen",
    "time_embedder",
    "vae2llm",
    "llm2vae",
    "latent_pos_embed",
)


def is_generation_parameter(name: str) -> bool:
    return any(marker in name for marker in _GENERATION_PARAMETER_MARKERS)


def freeze_generation_expert(model: nn.Module) -> list[str]:
    frozen_names = []
    for name, parameter in model.named_parameters():
        if is_generation_parameter(name):
            parameter.requires_grad_(False)
            frozen_names.append(name)
    if not frozen_names:
        raise RuntimeError("ROSS could not find BAGEL generation-expert parameters to freeze.")
    return frozen_names


def assert_generation_expert_has_no_grad(model: nn.Module) -> None:
    generation_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if is_generation_parameter(name)
    ]
    if not generation_parameters:
        raise RuntimeError("ROSS could not inspect BAGEL generation-expert parameters.")
    names_with_grad = [name for name, parameter in generation_parameters if parameter.grad is not None]
    if names_with_grad:
        raise RuntimeError(
            "Frozen ROSS generation-expert parameters received gradients: "
            + ", ".join(names_with_grad[:5])
        )
