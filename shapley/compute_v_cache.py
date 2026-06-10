from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch


def compute_v_cache(teacher_probs, val_labels, num_classes: int):
    num_teachers = len(teacher_probs)
    class_to_samples = {c: [] for c in range(num_classes)}
    for idx, label in enumerate(val_labels):
        class_to_samples[label].append(idx)

    v_cache = {c: {} for c in range(num_classes)}
    for c in range(num_classes):
        samples = class_to_samples[c]
        if not samples:
            continue
        sample_tensor = torch.tensor(samples, dtype=torch.long)
        for r in range(1, num_teachers + 1):
            for subset in combinations(range(num_teachers), r):
                probs_sum = teacher_probs[subset[0]][sample_tensor].clone()
                for i in subset[1:]:
                    probs_sum += teacher_probs[i][sample_tensor]
                probs_sum /= len(subset)
                preds = probs_sum.argmax(dim=1)
                correct = (preds == c).sum().item()
                v_cache[c][tuple(subset)] = correct / len(samples)

    return v_cache


def main():
    parser = argparse.ArgumentParser(description="Compute v_cache for Shapley valuation")
    default_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--input",
        type=str,
        default=str(default_root / "My" / "saved" / "teacher_probs_val.pt"),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(default_root / "My" / "saved" / "v_cache.pt"),
    )
    parser.add_argument("--num-classes", type=int, default=100)
    args = parser.parse_args()

    data = torch.load(args.input, map_location="cpu")
    teacher_probs = data["teacher_probs"]
    val_labels = data["val_labels"]

    v_cache = compute_v_cache(teacher_probs, val_labels, args.num_classes)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(v_cache, output_path)

    full_subset = tuple(range(len(teacher_probs)))
    avg_full = np.mean([v_cache[c][full_subset] for c in range(args.num_classes)])
    print(f"Saved v_cache to {output_path}")
    print(f"Average full-set accuracy across classes: {avg_full:.4f}")
    print("Class 0 (apple) subset accuracies:")
    for subset, acc in v_cache[0].items():
        print(f"  subset {subset}: {acc:.4f}")


if __name__ == "__main__":
    main()
