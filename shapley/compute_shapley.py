from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch


def compute_shapley_values(v_dict_c, n):
    phi = [0.0] * n
    for mask in range(1, 1 << n):
        subset = tuple(sorted([i for i in range(n) if (mask >> i) & 1]))
        v_subset = v_dict_c[subset]
        for i in subset:
            subset_without = tuple(sorted([x for x in subset if x != i]))
            v_without = v_dict_c.get(subset_without, 0.0)
            marginal = v_subset - v_without
            s = len(subset_without)
            weight = (math.factorial(s) * math.factorial(n - s - 1)) / math.factorial(n)
            phi[i] += weight * marginal
    return phi


def main():
    parser = argparse.ArgumentParser(description="Compute class-wise Shapley values from v_cache")
    default_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--input",
        type=str,
        default=str(default_root / "My" / "saved" / "v_cache.pt"),
    )
    parser.add_argument(
        "--output-shapley",
        type=str,
        default=str(default_root / "My" / "saved" / "shapley_values.npy"),
    )
    parser.add_argument(
        "--output-weights",
        type=str,
        default=str(default_root / "My" / "saved" / "class_teacher_weights.npy"),
    )
    args = parser.parse_args()

    v_cache = torch.load(args.input, map_location="cpu")
    num_classes = len(v_cache)
    # Determine number of teachers from the maximum subset size
    n = max(len(k) for k in v_cache[0].keys())
    print(f"Classes: {num_classes}, Teachers: {n}")

    phi_matrix = np.zeros((num_classes, n), dtype=np.float64)
    for c in range(num_classes):
        phi_matrix[c] = compute_shapley_values(v_cache[c], n)

    shapley_path = Path(args.output_shapley)
    shapley_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(shapley_path, phi_matrix)
    print(f"Saved Shapley values to {shapley_path}")

    epsilon = 1e-8
    weight_matrix = phi_matrix / (phi_matrix.sum(axis=1, keepdims=True) + epsilon)
    weights_path = Path(args.output_weights)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(weights_path, weight_matrix)
    print(f"Saved class-teacher weights to {weights_path}")

    print("\nClass 0 Shapley values and weights:")
    for i in range(n):
        print(f"  Teacher {i}: phi={phi_matrix[0][i]:.6f}, w={weight_matrix[0][i]:.4f}")
    print(f"Weight sum: {weight_matrix[0].sum():.6f}")


if __name__ == "__main__":
    main()
