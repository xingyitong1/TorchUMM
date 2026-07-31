from importlib import import_module


_EXPORTS = {
    "BagelBackbone": ("umm.backbones.bagel", "BagelBackbone"),
    "JanusProBackbone": ("umm.backbones.janus_pro", "JanusProBackbone"),
    "ShowOBackbone": ("umm.backbones.show_o", "ShowOBackbone"),
    "Emu3Backbone": ("umm.backbones.emu3.adapter", "Emu3Backbone"),
    "Emu3dot5Backbone": ("umm.backbones.emu3_5", "Emu3dot5Backbone"),
    "JanusFlowBackbone": ("umm.backbones.janus_flow", "JanusFlowBackbone"),
    "MMaDABackbone": ("umm.backbones.mmada", "MMaDABackbone"),
    "OvisU1Backbone": ("umm.backbones.ovis_u1", "OvisU1Backbone"),
    "OpenUniBackbone": ("umm.backbones.openuni", "OpenUniBackbone"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, class_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), class_name)
    globals()[name] = value
    return value
