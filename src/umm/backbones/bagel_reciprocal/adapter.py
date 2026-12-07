"""TorchUMM registration of the modified BAGEL's native inferencer."""

from umm.post_training.reciprocal.BAGEL.inferencer import InterleaveInferencer as ReciprocalBagelBackbone

__all__ = ["ReciprocalBagelBackbone"]
