"""CIFAR-100 Long-Tail dataset with exponential class sampling.

For imbalance factor rho, class c gets N_c = N_max * rho^{-c/(C-1)} samples,
where N_max = 500 (original per-class count in CIFAR-100 train).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100

from .cifar100 import CIFAR100_STATS, get_cifar100_transforms


def build_cifar100_lt_datasets(
    imbalance_factor: float = 100.0,
    data_root: str | None = None,
    val_size: int = 5000,
    seed: int = 42,
    num_workers: int = 4,
):
    """Build CIFAR-100 Long-Tail train/val/test datasets and loaders.

    Args:
        imbalance_factor: ratio of max/min class samples (e.g., 100 means
            most frequent class has 100x the samples of least frequent).
        data_root: directory to store/download CIFAR-100.
        val_size: number of samples in validation split (from training data).
        seed: random seed for reproducibility.
        num_workers: DataLoader worker threads.

    Returns:
        (train_loader, val_loader, test_loader,
         train_size, val_size_actual, test_size, class_counts)
    """
    if data_root is None:
        import os
        data_root = os.path.join(os.path.dirname(__file__), '..', '..', 'data')

    rng = np.random.default_rng(seed)

    train_transform, val_transform, test_transform = get_cifar100_transforms()

    # Full training set for sub-sampling
    full_train = CIFAR100(root=data_root, train=True, download=True,
                          transform=None)
    test_dataset = CIFAR100(root=data_root, train=False, download=True,
                            transform=test_transform)

    # ---- long-tail sub-sampling ----
    targets = np.array(full_train.targets)
    C = 100
    N_max = 500  # max samples per class in CIFAR-100

    class_counts = []
    lt_indices = []
    for c in range(C):
        n_c = max(1, int(N_max * (imbalance_factor ** (-c / (C - 1)))))
        class_counts.append(n_c)
        class_idx = np.where(targets == c)[0]
        selected = rng.choice(class_idx, size=n_c, replace=False)
        lt_indices.extend(selected.tolist())

    lt_indices = sorted(lt_indices)
    lt_train_dataset = Subset(
        CIFAR100(root=data_root, train=True, download=False,
                 transform=train_transform),
        lt_indices,
    )

    # ---- train / val split from LT subset ----
    total = len(lt_train_dataset)
    actual_val_size = min(val_size, total // 5)
    actual_train_size = total - actual_val_size

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = torch.utils.data.random_split(
        lt_train_dataset,
        [actual_train_size, actual_val_size],
        generator=generator,
    )
    # val uses eval transform — override by re-wrapping
    val_indices = lt_indices[-actual_val_size:] if actual_val_size > 0 else []
    val_dataset = Subset(
        CIFAR100(root=data_root, train=True, download=False,
                 transform=val_transform),
        val_indices,
    )

    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return (train_loader, val_loader, test_loader,
            actual_train_size, actual_val_size, len(test_dataset),
            np.array(class_counts))


def get_cifar100_lt_dataloaders(
    imbalance_factor: float = 100.0,
    batch_size: int = 128,
    num_workers: int = 4,
    data_root: str | None = None,
):
    """Convenience wrapper returning (train_loader, val_loader, test_loader, cls_counts)."""
    train_loader, val_loader, test_loader, n_train, n_val, n_test, cls_counts = \
        build_cifar100_lt_datasets(
            imbalance_factor=imbalance_factor,
            data_root=data_root,
            val_size=5000,
            num_workers=num_workers,
        )
    # Rebuild train loader with requested batch_size if different
    if batch_size != 128:
        train_loader = DataLoader(
            train_loader.dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True,
        )
    return train_loader, val_loader, test_loader, cls_counts
