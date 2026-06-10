"""Category-aware teacher weights lookup.

Loads the precomputed class_teacher_weights.npy (C x n_teachers matrix)
and provides efficient batched lookup during training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class CategoryWeights:
    """Load and serve category-level teacher weights.

    The weight matrix W ∈ R^{C x n} stores w_i^c: the normalized weight
    of teacher i for class c, derived from category-level Shapley values.

    Usage:
        cw = CategoryWeights()
        weights = cw.get_weights(labels_tensor)  # (B, n_teachers)
    """

    def __init__(
        self,
        weight_path: str | Path | None = None,
        device: str | torch.device = 'cpu',
    ):
        if weight_path is None:
            weight_path = Path(__file__).resolve().parents[1] / 'saved' / 'class_teacher_weights.npy'

        self.weight_path = Path(weight_path)
        self.device = device

        if not self.weight_path.exists():
            raise FileNotFoundError(
                f"Category weights not found at {self.weight_path}. "
                f"Run My/shapley/compute_shapley.py first."
            )

        weight_matrix = np.load(self.weight_path)  # (C, n_teachers)
        self.weight_matrix = torch.from_numpy(weight_matrix).float().to(device)
        self.num_classes, self.num_teachers = self.weight_matrix.shape

    def get_weights(self, labels: torch.Tensor) -> torch.Tensor:
        """Look up teacher weights for a batch of class labels.

        Args:
            labels: tensor of class indices, shape (B,), dtype long.

        Returns:
            weight matrix of shape (B, num_teachers).
        """
        if labels.device != self.weight_matrix.device:
            labels = labels.to(self.weight_matrix.device)
        return self.weight_matrix[labels]  # (B, n_teachers)

    def get_weight_for_class(self, class_idx: int) -> np.ndarray:
        """Get teacher weights for a single class (returns numpy array)."""
        return self.weight_matrix[class_idx].cpu().numpy()

    def to(self, device):
        """Move weights to a different device."""
        self.weight_matrix = self.weight_matrix.to(device)
        return self
