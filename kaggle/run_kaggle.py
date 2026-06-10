#!/usr/bin/env python
"""Kaggle GPU training: run all baseline experiments.
Usage: !python /kaggle/working/My/kaggle/run_kaggle.py
"""

import sys, os, time, torch

KAGGLE_ROOT = '/kaggle/working'
if os.path.exists(KAGGLE_ROOT):
    sys.path.insert(0, KAGGLE_ROOT)

print(f'PyTorch: {torch.__version__}  CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

EXPERIMENTS = [
    ('average_ensemble', 'cifar100'),
    ('demkd', 'cifar100'),
    ('okd', 'cifar100'),
]

from My.train_distill import main as train_main

RESULTS = {}
for method, dataset in EXPERIMENTS:
    print(f'\n{"="*60}')
    print(f'>>> {method}')
    print(f'{"="*60}')
    start = time.time()
    sys.argv = ['train_distill.py', '--method', method, '--dataset', dataset,
                '--device', 'cuda', '--epochs', '200', '--batch-size', '128']
    try:
        train_main()
        elapsed = time.time() - start
        p = f'My/checkpoints/distill/{method}/{dataset}/results.pt'
        if os.path.exists(p):
            r = torch.load(p, map_location='cpu')
            RESULTS[method] = f"Test={r['test_acc']:.2f}%  BestVal={r['best_val_acc']:.2f}%  Time={elapsed/60:.0f}min"
        else:
            RESULTS[method] = f'Done but no results.pt (check above)'
    except Exception as e:
        RESULTS[method] = f'ERROR: {e}'

print(f'\n{"="*60}')
print('COMPLETE RESULTS')
print(f'{"="*60}')
for m, r in RESULTS.items():
    print(f'{m:25s} {r}')
