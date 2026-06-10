"""Load precomputed global channel importance beta values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class BetaValues:
    """Load and serve precomputed channel importance beta values.

    Beta values are computed offline by compute_beta.py and stored as
    .npy files in My/saved/beta/.

    File naming: {teacher_name}_layer{t_idx}.npy
    Each file contains a 1-D array of shape (C_l,) — softmax-normalized
    per-channel importance weights for that teacher-layer.

    Usage:
        bv = BetaValues()
        beta = bv.get_beta('resnet32x4', 2)  # layer index 2
    """

    def __init__(
        self,
        beta_dir: str | Path | None = None,
        device: str | torch.device = 'cpu',
    ):
        if beta_dir is None:
            beta_dir = Path(__file__).resolve().parents[1] / 'saved' / 'beta'

        self.beta_dir = Path(beta_dir)
        self.device = device
        self._cache: dict[str, torch.Tensor] = {}

    def _load_file(self, teacher_name: str, layer_idx: int) -> torch.Tensor:
        """Load a single beta file, caching in memory."""
        key = f'{teacher_name}_l{layer_idx}'
        if key in self._cache:
            return self._cache[key]

        path = self.beta_dir / f'{teacher_name}_layer{layer_idx}.npy'
        if not path.exists():
            raise FileNotFoundError(
                f'Beta file not found: {path}. '
                f'Run My/beta/compute_beta.py first.'
            )

        arr = np.load(path)
        tensor = torch.from_numpy(arr).float().to(self.device)
        self._cache[key] = tensor
        return tensor

    def get_beta(
        self, teacher_name: str, layer_idx: int,
    ) -> torch.Tensor:
        """Get beta vector for a specific teacher and layer.

        Args:
            teacher_name: e.g., 'resnet32x4'.
            layer_idx: teacher feature index (e.g., 2 for f2).

        Returns:
            1-D tensor of shape (C_l,), sum ≈ 1.0.
        """
        return self._load_file(teacher_name, layer_idx)

    def get_beta_for_alignment(
        self, teacher_name: str, alignment_list: list[dict],
    ) -> dict[int, torch.Tensor]:
        """Get beta for all layers used in alignment config.

        Args:
            teacher_name: teacher model name.
            alignment_list: list of {t_idx, s_idx, t_ch, s_ch} dicts.

        Returns:
            dict mapping t_idx → beta tensor of shape (C_l,).
        """
        result = {}
        for cfg in alignment_list:
            t_idx = cfg['t_idx']
            if t_idx not in result:
                result[t_idx] = self.get_beta(teacher_name, t_idx)
        return result

    def to(self, device):
        """Move all cached tensors to a different device."""
        self.device = device
        for key in self._cache:
            self._cache[key] = self._cache[key].to(device)
        return self
