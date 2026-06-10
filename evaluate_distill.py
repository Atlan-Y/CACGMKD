"""Evaluate a trained distillation student model.

Usage:
  python My/evaluate_distill.py --ckpt My/checkpoints/distill/ours_cat_feat/cifar100/best.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def main():
    parser = argparse.ArgumentParser(description='Evaluate distilled student model')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to checkpoint')
    parser.add_argument('--dataset', type=str, default='cifar100',
                        choices=['cifar100', 'cifar100_lt'],
                        help='Dataset')
    parser.add_argument('--imbalance', type=float, default=100,
                        help='Imbalance factor for LT')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--teachers', nargs='+',
                        default=['resnet32x4', 'vgg13', 'wrn_40_2', 'shufflenetv2'],
                        help='Teacher names used for training')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location=device)
    train_args = ckpt.get('args', {})
    method = train_args.get('method', 'unknown')
    teacher_names = train_args.get('teachers', args.teachers)
    print(f'Method: {method}')
    print(f'Teachers: {teacher_names}')

    # Build student
    from My.train_distill import build_student
    student = build_student(teacher_names, num_classes=100)
    student.load_state_dict(ckpt['student'])
    student.to(device)
    student.eval()

    # Build dataset
    from My.train_distill import build_dataset
    _, _, test_loader, _ = build_dataset(
        args.dataset, args.imbalance, args.batch_size, args.num_workers,
    )

    # Evaluate
    from My.train_distill import validate
    test_acc, test_acc5, test_loss = validate(test_loader, student, device)

    print(f'\n{"="*40}')
    print(f'Test Results:')
    print(f'  Acc@1: {test_acc:.2f}%')
    print(f'  Acc@5: {test_acc5:.2f}%')
    print(f'  Loss:  {test_loss:.4f}')
    print(f'{"="*40}')


if __name__ == '__main__':
    main()
