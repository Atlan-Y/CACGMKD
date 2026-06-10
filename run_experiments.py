"""Orchestration script: run all baselines + proposed methods.

Runs each method with multiple seeds and collects results.

Usage:
  python My/run_experiments.py --methods okd,average_ensemble,demkd,ours_cat,ours_cat_feat --dataset cifar100 --seeds 42,123,456
  python My/run_experiments.py --quick  # single-seed quick test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def run_method(method, dataset, imbalance, seed, extra_args=None):
    """Run one experiment and return test accuracy."""
    cmd = [
        sys.executable, '-u', str(Path(__file__).resolve().parent / 'train_distill.py'),
        '--method', method,
        '--dataset', dataset,
        '--imbalance', str(imbalance),
        '--seed', str(seed),
    ]
    if extra_args:
        for k, v in extra_args.items():
            cmd.extend([f'--{k}', str(v)])

    print(f'\n{"="*70}')
    print(f'Running: {" ".join(cmd)}')
    print(f'{"="*70}\n')

    start = time.time()
    try:
        result = subprocess.run(cmd, check=True, capture_output=False, text=True)
        elapsed = time.time() - start
        print(f'Completed in {elapsed:.1f}s')
        return elapsed
    except subprocess.CalledProcessError as e:
        print(f'FAILED with exit code {e.returncode}')
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Run all KD experiments')
    parser.add_argument('--methods', type=str,
                        default='okd,average_ensemble,demkd,ours_cat,ours_cat_feat',
                        help='Comma-separated method list')
    parser.add_argument('--dataset', type=str, default='cifar100',
                        choices=['cifar100', 'cifar100_lt'])
    parser.add_argument('--imbalance', type=float, default=100.0)
    parser.add_argument('--seeds', type=str, default='42',
                        help='Comma-separated seeds')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--quick', action='store_true',
                        help='Quick test: 10 epochs, 1 seed')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(',')]
    seeds = [int(s.strip()) for s in args.seeds.split(',')]

    if args.quick:
        seeds = [42]
        args.epochs = 10
        args.dataset = 'cifar100'

    print(f'Methods: {methods}')
    print(f'Seeds: {seeds}')
    print(f'Dataset: {args.dataset}')
    print(f'Epochs: {args.epochs}')

    extra_args = {
        'epochs': str(args.epochs),
        'device': str(args.device),
    }

    results = {}
    for method in methods:
        method_results = []
        for seed in seeds:
            elapsed = run_method(method, args.dataset, args.imbalance, seed, extra_args)
            method_results.append({'seed': seed, 'elapsed': elapsed})
        results[method] = method_results

    # ---- summary ----
    print(f'\n{"="*70}')
    print('SUMMARY')
    print(f'{"="*70}')

    # Collect test accuracies from saved results
    save_root = Path(__file__).resolve().parent / 'checkpoints' / 'distill'
    for method in methods:
        save_dir = save_root / method / args.dataset
        if args.dataset == 'cifar100_lt':
            save_dir = save_dir / f'imb{args.imbalance}'
        results_path = save_dir / 'results.pt'
        if results_path.exists():
            result = torch.load(results_path, map_location='cpu')
            print(f'{method:25s}  test_acc={result["test_acc"]:.2f}%  '
                  f'val_acc={result["best_val_acc"]:.2f}%')
        else:
            print(f'{method:25s}  NO RESULTS FILE')

    print(f'\nDone.')


if __name__ == '__main__':
    main()
