from __future__ import annotations

from importlib import import_module
from typing import Any

from umm.core import registry
from umm.inference.batcher import batch_iter
from umm.inference.generation import run_editing, run_generation, run_understanding
from umm.inference.multimodal_inputs import InferenceRequest, normalize_request


_BUILTIN_BACKBONES = {
    "bagel": ("umm.backbones.bagel", "BagelBackbone"),
    "bagel_reciprocal": ("umm.backbones.bagel_reciprocal", "ReciprocalBagelBackbone"),
    "janus_pro": ("umm.backbones.janus_pro", "JanusProBackbone"),
    "show_o": ("umm.backbones.show_o", "ShowOBackbone"),
    "show_o2": ("umm.backbones.show_o", "ShowOBackbone"),
    "emu3": ("umm.backbones.emu3", "Emu3Backbone"),
    "omnigen2": ("umm.backbones.omnigen2", "OmniGen2Backbone"),
    "blip3o": ("umm.backbones.blip3o", "Blip3oBackbone"),
    "tokenflow": ("umm.backbones.tokenflow", "TokenFlowBackbone"),
    "deepgen": ("umm.backbones.deepgen", "DeepGenBackbone"),
    "emu3_5": ("umm.backbones.emu3_5", "Emu3dot5Backbone"),
    "janus_flow": ("umm.backbones.janus_flow", "JanusFlowBackbone"),
    "mmada": ("umm.backbones.mmada", "MMaDABackbone"),
    "ovis_u1": ("umm.backbones.ovis_u1", "OvisU1Backbone"),
    "scale_rae": ("umm.backbones.scale_rae", "ScaleRAEBackbone"),
    "openuni": ("umm.backbones.openuni", "OpenUniBackbone"),
}


def register_builtin_backbones(backbone_name: str | None = None) -> None:
    """Register only the requested adapter, avoiding unrelated model dependencies."""
    names = (backbone_name,) if backbone_name else _BUILTIN_BACKBONES
    for name in names:
        if name in registry.list_registered("backbone"):
            continue
        try:
            module_name, class_name = _BUILTIN_BACKBONES[name]
        except KeyError as exc:
            raise KeyError(f"Unknown builtin backbone `{name}`.") from exc
        registry.register("backbone", name, getattr(import_module(module_name), class_name))


class InferencePipeline:
    def __init__(self, backbone_name: str, backbone_cfg: dict[str, Any] | None = None) -> None:
        register_builtin_backbones(backbone_name)
        self.backbone_name = backbone_name
        self.backbone_cfg = backbone_cfg or {}
        self.backbone = self._build_backbone(backbone_name)
        self._load_backbone()

    def _build_backbone(self, backbone_name: str) -> Any:
        try:
            factory = registry.get("backbone", backbone_name)
        except KeyError as exc:
            available = registry.list_registered("backbone")
            raise KeyError(
                f"Unknown backbone `{backbone_name}`. Registered backbones: {available}"
            ) from exc
        return factory()

    def _load_backbone(self) -> None:
        if hasattr(self.backbone, "load"):
            self.backbone.load(self.backbone_cfg)

    def run(self, payload: InferenceRequest | dict[str, Any]) -> Any:
        request = normalize_request(payload)
        if request.backbone != self.backbone_name:
            raise ValueError(
                f"Pipeline backbone is `{self.backbone_name}` but request asks for `{request.backbone}`."
            )

        batch = request.to_batch()
        if request.output_path:
            batch["output_path"] = request.output_path

        if request.task == "generation":
            return run_generation(self.backbone, batch, request.params)
        if request.task == "editing":
            return run_editing(self.backbone, batch, request.params)
        if request.task == "understanding":
            return run_understanding(self.backbone, batch, request.params)
        raise ValueError(f"Unsupported task: {request.task}")

    def run_many(
        self,
        payloads: list[InferenceRequest | dict[str, Any]],
        batch_size: int = 1,
    ) -> list[Any]:
        results: list[Any] = []
        for group in batch_iter(payloads, batch_size=batch_size):
            for payload in group:
                results.append(self.run(payload))
        return results
