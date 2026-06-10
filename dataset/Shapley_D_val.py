from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


def build_shapley_d_val_loader(
    k_per_class: int = 20,
    seed: int = 42,
    batch_size: int = 128,
    num_workers: int = 4,
    data_root: str | Path | None = None,
    download: bool = True,
):
    root = Path(data_root) if data_root is not None else Path(__file__).resolve().parents[2] / 'data' / 'cifar100'
    root.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    testset = torchvision.datasets.CIFAR100(root=str(root), train=False, download=download, transform=transform)

    targets = np.array(testset.targets)
    class_indices = {c: np.where(targets == c)[0] for c in range(100)}

    rng = np.random.default_rng(seed)
    val_indices = []
    for c in range(100):
        chosen = rng.choice(class_indices[c], k_per_class, replace=False)
        val_indices.extend(chosen.tolist())

    val_dataset = Subset(testset, val_indices)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return val_dataset, val_loader


if __name__ == '__main__':
    dataset, loader = build_shapley_d_val_loader()
    print(f'D_val size: {len(dataset)}')