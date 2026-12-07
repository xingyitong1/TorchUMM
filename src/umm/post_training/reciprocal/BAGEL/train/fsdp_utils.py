"""BAGEL's FSDP block policy with shared reciprocal checkpoint utilities."""

from ...distributed import wrap_fsdp, save_checkpoint, load_checkpoint
from ...predictor import PredictorBlock
from ..modeling.bagel.qwen2_navit import Qwen2MoTDecoderLayer
from ..modeling.bagel.siglip_navit import SiglipEncoderLayer

__all__ = ["wrap_bagel", "save_checkpoint", "load_checkpoint"]


def wrap_bagel(model, device, **kwargs):
    return wrap_fsdp(model, (Qwen2MoTDecoderLayer, SiglipEncoderLayer, PredictorBlock), device, **kwargs)
