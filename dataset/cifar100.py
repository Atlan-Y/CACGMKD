from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset, random_split


CIFAR100_STATS = {
    'mean': (0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
    'std': (0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
}


def get_cifar100_transforms() -> Tuple[transforms.Compose, transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_STATS['mean'], CIFAR100_STATS['std']),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_STATS['mean'], CIFAR100_STATS['std']),
    ])
    return train_transform, eval_transform, eval_transform


def build_cifar100_datasets(
    data_root: Optional[str | Path] = None,
    download: bool = True,
):
    root = Path(data_root) if data_root is not None else Path(__file__).resolve().parents[2] / 'data' / 'cifar100'
    root.mkdir(parents=True, exist_ok=True)

    train_transform, val_transform, test_transform = get_cifar100_transforms()

    train_dataset = torchvision.datasets.CIFAR100(
        root=str(root),
        train=True,
        download=download,
        transform=train_transform,
    )
    val_dataset = torchvision.datasets.CIFAR100(
        root=str(root),
        train=True,
        download=download,
        transform=val_transform,
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root=str(root),
        train=False,
        download=download,
        transform=test_transform,
    )
    return train_dataset, val_dataset, test_dataset


def split_cifar100_train_val(
    train_dataset,
    val_size: int = 5000,
    seed: int = 42,
):
    if val_size <= 0 or val_size >= len(train_dataset):
        raise ValueError('val_size must be in the range (0, len(train_dataset))')

    train_size = len(train_dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size], generator=generator)
    return train_subset, val_subset


def get_cifar100_dataloaders(
    batch_size: int = 128,
    num_workers: int = 4,
    val_size: int = 5000,
    seed: int = 42,
    data_root: Optional[str | Path] = None,
    download: bool = True,
    pin_memory: bool = True,
):
    train_dataset, val_dataset, test_dataset = build_cifar100_datasets(data_root=data_root, download=download)
    train_subset, val_subset = split_cifar100_train_val(train_dataset, val_size=val_size, seed=seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, len(train_subset), len(val_subset), len(test_dataset)
