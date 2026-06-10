from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim

from My.dataset import get_cifar100_dataloaders
from My.teacher import build_teacher, get_teacher_config


def evaluate(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, targets in data_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, targets)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)
            loss_sum += loss.item() * targets.size(0)
    return loss_sum / total, 100.0 * correct / total


def train_one_epoch(model, data_loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    total = 0

    for images, targets in data_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)
        correct += (predictions == targets).sum().item()
        total += targets.size(0)
        loss_sum += loss.item() * targets.size(0)

    return loss_sum / total, 100.0 * correct / total


def make_scheduler(optimizer, milestones, gamma):
    return optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)


def load_training_checkpoint(checkpoint_path, device):
    if not checkpoint_path.exists():
        return None
    return torch.load(str(checkpoint_path), map_location=device)


def train_teacher(name, args):
    config = get_teacher_config(name)
    batch_size = args.batch_size or config['batch_size']
    epochs = args.epochs or config['epochs']
    learning_rate = args.learning_rate or config['learning_rate']
    milestones = args.lr_decay_epochs or config['lr_decay_epochs']
    lr_decay_rate = args.lr_decay_rate or config['lr_decay_rate']
    weight_decay = args.weight_decay or config['weight_decay']
    momentum = args.momentum or config['momentum']

    train_loader, val_loader, test_loader, train_size, val_size, test_size = get_cifar100_dataloaders(
        batch_size=batch_size,
        num_workers=args.num_workers,
        val_size=args.val_size,
        seed=args.seed,
        data_root=args.data_root,
        download=not args.no_download,
    )

    device = torch.device(args.device)
    model = build_teacher(name, pretrained=False).to(device)
    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    scheduler = make_scheduler(optimizer, milestones=milestones, gamma=lr_decay_rate)

    save_dir = Path(args.save_root) / name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / 'best.pth'
    last_path = save_dir / 'last.pth'

    best_val_acc = 0.0
    history = []
    start_epoch = 1

    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = load_training_checkpoint(last_path, device=args.device)
        if resume_checkpoint is not None:
            resume_epoch = int(resume_checkpoint.get('epoch', 0))
            if resume_epoch > 0:
                model.load_state_dict(resume_checkpoint['model'])
                if 'optimizer' in resume_checkpoint:
                    optimizer.load_state_dict(resume_checkpoint['optimizer'])
                if 'scheduler' in resume_checkpoint:
                    scheduler.load_state_dict(resume_checkpoint['scheduler'])
                else:
                    scheduler.last_epoch = resume_epoch
                    scheduler._last_lr = [group['lr'] for group in optimizer.param_groups]

                history = list(resume_checkpoint.get('history', []))
                best_val_acc = float(
                    resume_checkpoint.get(
                        'best_val_acc',
                        max((item.get('val_acc', 0.0) for item in history), default=0.0),
                    )
                )
                start_epoch = resume_epoch + 1
                print(f'[{name}] resume from {last_path} at epoch {resume_epoch:03d}')

    if start_epoch > epochs:
        print(f'[{name}] already finished at epoch {start_epoch - 1:03d}; skipping training loop')
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(f'[{name}] finished: best_val_acc={best_val_acc:.2f}% test_acc={test_acc:.2f}%')
        print(f'[{name}] saved: {best_path}')
        print(f'[{name}] saved: {last_path}')
        return

    print(f'==> training {name}')
    print(f'    train_size={train_size} val_size={val_size} test_size={test_size}')
    print(f'    batch_size={batch_size} epochs={epochs} lr={learning_rate} milestones={milestones} gamma={lr_decay_rate}')

    for epoch in range(start_epoch, epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        elapsed = time.time() - start

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': optimizer.param_groups[0]['lr'],
        })

        print(
            f'[{name}] epoch {epoch:03d}/{epochs} '
            f'train_loss={train_loss:.4f} train_acc={train_acc:.2f}% '
            f'val_loss={val_loss:.4f} val_acc={val_acc:.2f}% '
            f'lr={optimizer.param_groups[0]["lr"]:.5f} '
            f'time={elapsed:.1f}s'
        )

        state = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'history': history,
            'best_val_acc': best_val_acc,
            'config': {
                'batch_size': batch_size,
                'epochs': epochs,
                'learning_rate': learning_rate,
                'lr_decay_epochs': milestones,
                'lr_decay_rate': lr_decay_rate,
                'momentum': momentum,
                'weight_decay': weight_decay,
                'val_size': args.val_size,
                'seed': args.seed,
            },
        }
        torch.save(state, last_path)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(state, best_path)

    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f'[{name}] finished: best_val_acc={best_val_acc:.2f}% test_acc={test_acc:.2f}%')
    print(f'[{name}] saved: {best_path}')
    print(f'[{name}] saved: {last_path}')


def main():
    parser = argparse.ArgumentParser(description='Train teacher models on CIFAR-100')
    parser.add_argument('--models', nargs='+', default=['resnet32x4', 'vgg13', 'wrn_40_2', 'shufflenetv2'])
    parser.add_argument('--save-root', type=str, default=str(PROJECT_ROOT / 'My' / 'checkpoints'))
    parser.add_argument('--data-root', type=str, default=None)
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--val-size', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--lr-decay-epochs', nargs='+', type=int, default=None)
    parser.add_argument('--lr-decay-rate', type=float, default=None)
    parser.add_argument('--momentum', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=None)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()

    args.resume = not args.no_resume

    for name in args.models:
        train_teacher(name, args)


if __name__ == '__main__':
    main()
