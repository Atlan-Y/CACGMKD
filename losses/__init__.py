"""Loss functions for fine-grained multi-teacher knowledge distillation."""

from .kd_losses import WeightedDistillKL, WeightedHintLoss, compute_entropy_weights
from .category_weights import CategoryWeights

__all__ = [
    'WeightedDistillKL',
    'WeightedHintLoss',
    'compute_entropy_weights',
    'CategoryWeights',
]
