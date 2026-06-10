from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from My.dataset import get_cifar100_dataloaders
from My.teacher import build_teacher, get_teacher_config, get_teacher_weight_path, load_teacher_checkpoint


def build_eval_teacher(name, map_location='cpu'):
    if name.lower() == 'vgg13':
        from RepDistiller.models.vgg import vgg13_bn as repdistiller_vgg13_bn

        model = repdistiller_vgg13_bn(num_classes=100)
        state_dict = load_teacher_checkpoint(get_teacher_weight_path(name), map_location=map_location)
        model.load_state_dict(state_dict)
        return model

    return build_teacher(name, pretrained=True, map_location=map_location)


def evaluate(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in data_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description='Evaluate My teacher models on CIFAR-100 validation split')
    parser.add_argument('--models', nargs='+', default=['resnet32x4', 'vgg13', 'wrn_40_2', 'shufflenetv2'])
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--val-size', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data-root', type=str, default=None)
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-pretrained', action='store_true', help='evaluate randomly initialized models')
    args = parser.parse_args()

    _, val_loader, test_loader, _, _, _ = get_cifar100_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_size=args.val_size,
        seed=args.seed,
        data_root=args.data_root,
        download=not args.no_download,
    )

    device = torch.device(args.device)

    for name in args.models:
        config = get_teacher_config(name)
        try:
            model = build_eval_teacher(name, map_location='cpu') if not args.no_pretrained else build_teacher(name, pretrained=False, map_location='cpu')
        except FileNotFoundError as error:
            print(f'{name}: skipped ({error})')
            continue
        model = model.to(device)
        val_accuracy = evaluate(model, val_loader, device)
        test_accuracy = evaluate(model, test_loader, device)
        print(
            f'{name}: val_acc={val_accuracy:.2f}% | test_acc={test_accuracy:.2f}% | '
            f'expected_top1={config["expected_top1"]} | weight={get_teacher_weight_path(name)}'
        )


if __name__ == '__main__':
    main()
