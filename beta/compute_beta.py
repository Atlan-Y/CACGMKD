"""Compute global channel importance beta via gradient response.

For each teacher T_i and each selected feature layer l, computes:
  g_{i,k}^{(l)}(x) = (1/HW) * sum_{h,w} d(z_i^{(y)}) / d(A_{i,k}^{(l)}[h,w])
  beta_{i,k}^{(l)} = softmax( mean_{x in D_val} |g_{i,k}^{(l)}(x)| )

where z_i^{(y)} is the logit for the correct class y.

The result is saved to My/saved/beta/ as one .npy file per teacher,
each containing a list of arrays (one per selected feature layer).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def compute_beta_for_teacher(
    model: torch.nn.Module,
    feat_layer_indices: list[int],
    d_val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    teacher_name: str = '',
) -> list[np.ndarray]:
    """Compute beta for one teacher across selected layers.

    Uses torch.autograd.grad to compute per-sample gradients of the
    correct-class logit w.r.t. each feature map.

    Args:
        model: teacher model (supports is_feat=True).
        feat_layer_indices: which feature indices to compute beta for.
        d_val_loader: DataLoader over D_val.
        device: torch device.
        teacher_name: label for progress display.

    Returns:
        list of np.ndarray, each shape (C_l,) — softmax-normalized beta
        for one layer, in the same order as feat_layer_indices.
    """
    model.eval()
    model.to(device)

    # Accumulators: one per layer
    accumulators = [None] * len(feat_layer_indices)  # each: (C_l,)
    sample_count = 0

    pbar = tqdm(d_val_loader, desc=f'Beta [{teacher_name}]', leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        # Forward with feature extraction, retain graph for grad
        feats, logits = model(images, is_feat=True)

        # For each selected layer, accumulate gradient response
        for layer_pos, t_idx in enumerate(feat_layer_indices):
            target_feat = feats[t_idx]  # (B, C, H, W)

            # Compute gradient of sum of correct-class logits w.r.t. features
            # This is equivalent to per-sample gradients but vectorized over batch
            scores = logits[range(images.size(0)), labels].sum()  # scalar
            grad = torch.autograd.grad(
                scores, target_feat,
                retain_graph=True,
                create_graph=False,
            )[0]  # (B, C, H, W) — per-sample gradients

            # For each sample: GAP + abs, then sum over batch
            grad_abs = grad.abs()  # (B, C, H, W)
            channel_grads = grad_abs.mean(dim=[2, 3])  # (B, C)
            batch_sum = channel_grads.sum(dim=0).detach().cpu()  # (C,)

            if accumulators[layer_pos] is None:
                accumulators[layer_pos] = batch_sum
            else:
                accumulators[layer_pos] += batch_sum

        sample_count += images.size(0)

    # Average and softmax-normalize per layer
    beta_list = []
    for layer_pos, acc in enumerate(accumulators):
        if acc is None:
            raise RuntimeError(
                f'No gradients accumulated for {teacher_name} layer {feat_layer_indices[layer_pos]}'
            )
        beta_raw = acc / sample_count  # (C_l,)
        # L2 normalization (preserves variance between channels)
        # Each beta_k proportional to gradient magnitude, norm = 1
        beta_l2 = beta_raw / (beta_raw.norm(p=2) + 1e-8)  # (C_l,)
        beta_list.append(beta_l2.numpy())

    return beta_list


def main():
    parser = argparse.ArgumentParser(
        description='Compute global channel importance beta via gradient response'
    )
    parser.add_argument('--data-root', type=str, default=None,
                        help='Root for CIFAR-100 data')
    parser.add_argument('--k-per-class', type=int, default=20,
                        help='Samples per class in D_val')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda / cpu)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for beta files')
    parser.add_argument('--teachers', nargs='+',
                        default=['resnet32x4', 'vgg13', 'wrn_40_2', 'shufflenetv2'],
                        help='Teacher models to process')
    args = parser.parse_args()

    # Resolve paths
    _proj_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_proj_root))

    if args.output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / 'saved' / 'beta'
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ---- Build D_val ----
    from My.dataset.Shapley_D_val import build_shapley_d_val_loader
    _, d_val_loader = build_shapley_d_val_loader(
        k_per_class=args.k_per_class,
        data_root=args.data_root,
    )
    print(f'D_val: {len(d_val_loader.dataset)} samples')

    # ---- Teacher feat layer config ----
    from My.teacher.params import TEACHER_FEAT_LAYERS, build_teacher_with_feat

    for t_name in args.teachers:
        print(f'\n{"="*50}')
        print(f'Computing beta for {t_name}')
        print(f'{"="*50}')

        # Build teacher with is_feat support
        model = build_teacher_with_feat(t_name, pretrained=True, map_location='cpu')
        feat_indices = TEACHER_FEAT_LAYERS[t_name]

        print(f'  Feature layers: {feat_indices}')

        # Compute beta
        beta_list = compute_beta_for_teacher(
            model, feat_indices, d_val_loader, device, teacher_name=t_name,
        )

        # Save
        for pos, (t_idx, beta) in enumerate(zip(feat_indices, beta_list)):
            out_path = output_dir / f'{t_name}_layer{t_idx}.npy'
            np.save(out_path, beta)
            print(f'  Saved {out_path}  shape={beta.shape}  sum={beta.sum():.6f}')

    print('\nBeta computation complete.')


if __name__ == '__main__':
    main()
