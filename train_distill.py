"""Fine-Grained Multi-Teacher Knowledge Distillation Training.

Implements the paper "Fine-Grained Multi-Teacher Knowledge Distillation
with Category-Aware Cooperative Game".

Methods:
  okd               Single best teacher KD (resnet32x4)
  average_ensemble  Equal-weight multi-teacher logits KD
  demkd             Entropy-based adaptive teacher weighting
  ours_cat          Category Shapley weights for logits KD (no feature)
  ours_cat_feat     Full method: Cat-Shapley + channel-weighted feature KD

Usage:
  python My/train_distill.py --method ours_cat_feat --dataset cifar100
  python My/train_distill.py --method ours_cat --dataset cifar100_lt --imbalance 100
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

# Ensure project root is on path
_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


# ======================================================================
# Utilities
# ======================================================================

class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Compute top-k accuracy."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# ======================================================================
# Dataset builders
# ======================================================================

def build_dataset(dataset_name, imbalance=100, batch_size=128, num_workers=4):
    """Build train/val/test loaders for the specified dataset."""
    if dataset_name == 'cifar100':
        from My.dataset.cifar100 import get_cifar100_dataloaders
        train_loader, val_loader, test_loader, n_train, n_val, n_test = \
            get_cifar100_dataloaders(batch_size=batch_size, num_workers=num_workers)
        class_counts = None
    elif dataset_name == 'cifar100_lt':
        from My.dataset.cifar100_lt import build_cifar100_lt_datasets
        train_loader, val_loader, test_loader, n_train, n_val, n_test, class_counts = \
            build_cifar100_lt_datasets(imbalance_factor=imbalance, num_workers=num_workers)
        # Rebuild with requested batch size
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_loader.dataset, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers, pin_memory=True)
    else:
        raise ValueError(f'Unknown dataset: {dataset_name}')

    return train_loader, val_loader, test_loader, class_counts


# ======================================================================
# Model builders
# ======================================================================

def build_teachers(teacher_names, device):
    """Build teacher models with is_feat support."""
    from My.teacher.params import build_teacher_with_feat
    teachers = {}
    for name in teacher_names:
        model = build_teacher_with_feat(name, pretrained=True, map_location='cpu')
        model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        teachers[name] = model
    return teachers


def build_student(teacher_names, num_classes=100):
    """Build StudentNetExtended with projection heads."""
    from My.teacher.params import (
        TEACHER_FINAL_CHANNELS,
        TEACHER_STUDENT_ALIGNMENT,
    )
    from My.student.mobilenetv2_extended import StudentNetExtended

    # Build alignment configs
    alignment_configs = []
    for t_name in teacher_names:
        if t_name in TEACHER_STUDENT_ALIGNMENT:
            alignment_configs.append({
                'teacher_name': t_name,
                'layers': TEACHER_STUDENT_ALIGNMENT[t_name],
            })

    final_channels = {
        t_name: TEACHER_FINAL_CHANNELS.get(t_name, 256)
        for t_name in teacher_names
    }

    model = StudentNetExtended(
        num_classes=num_classes,
        alignment_configs=alignment_configs,
        final_teacher_channels=final_channels,
    )
    return model


# ======================================================================
# Loss computation (per method)
# ======================================================================

def compute_kd_loss(method, logit_s, logit_t_list, targets, category_weights, T):
    """Compute logits-level KD loss.

    Returns: (loss_tensor, teacher_weights_for_logging)
    """
    from My.losses.kd_losses import WeightedDistillKL, compute_entropy_weights

    criterion_kd = WeightedDistillKL(T=T)

    if method == 'okd':
        # Single best teacher (first in list = resnet32x4)
        teacher_idx = 0
        weights = torch.zeros(targets.size(0), len(logit_t_list),
                              device=logit_s.device)
        weights[:, teacher_idx] = 1.0
        loss = criterion_kd(logit_s, logit_t_list, weights)
        return loss, weights

    elif method == 'average_ensemble':
        weights = torch.ones(targets.size(0), len(logit_t_list),
                             device=logit_s.device) / len(logit_t_list)
        loss = criterion_kd(logit_s, logit_t_list, weights)
        return loss, weights

    elif method == 'demkd':
        weights = compute_entropy_weights(logit_t_list)
        loss = criterion_kd(logit_s, logit_t_list, weights)
        return loss, weights

    elif method in ('ours_cat', 'ours_cat_feat'):
        weights = category_weights.get_weights(targets)
        loss = criterion_kd(logit_s, logit_t_list, weights)
        return loss, weights

    else:
        raise ValueError(f'Unknown method: {method}')


def compute_feat_loss(method, student_int_feats, teacher_feats_dict,
                      targets, category_weights, beta_values,
                      student_model, teacher_names,
                      alignment_configs):
    """Compute channel-weighted feature distillation loss.

    Only active for 'ours_cat_feat'.
    """
    if method != 'ours_cat_feat':
        return torch.tensor(0.0, device=targets.device)

    cat_weights = category_weights.get_weights(targets)  # (B, n_teachers)

    total_feat_loss = torch.tensor(0.0, device=targets.device)
    n_teacher_layers = 0

    for t_idx, t_name in enumerate(teacher_names):
        if t_name not in alignment_configs:
            continue
        cfg = alignment_configs[t_name]
        layers = cfg if isinstance(cfg, list) else cfg['layers']
        t_feats = teacher_feats_dict[t_name]

        for layer_cfg in layers:
            t_layer_idx = layer_cfg['t_idx']
            s_stage_idx = layer_cfg['s_idx']

            # Get teacher feature
            t_feat = t_feats[t_layer_idx].detach()  # (B, C_t, H, W)

            # Get student intermediate feature
            s_feat_raw = student_int_feats[s_stage_idx]  # (B, C_s, H, W)

            # Project student to teacher channels
            proj_key = f'{t_name}_l{t_layer_idx}'
            s_feat = student_model.int_projs[proj_key](s_feat_raw)

            # Get beta for this teacher-layer (L2-normalized, not softmax)
            beta = beta_values.get_beta(t_name, t_layer_idx)  # (C_t,)
            beta = beta.to(device=s_feat.device)

            # Raw per-sample per-channel MSE: (B, C_t)
            diff_sq = (s_feat - t_feat) ** 2  # (B, C_t, H, W)
            per_channel_mse = diff_sq.mean(dim=[2, 3])  # (B, C_t)

            # Channel-weighted MSE: λ_{i,k} = w_i^c × β_k
            w_per_sample = cat_weights[:, t_idx]  # (B,)
            lambda_weights = w_per_sample.unsqueeze(1) * beta.unsqueeze(0)  # (B, C_t)

            # Weighted sum over channels, mean over batch
            weighted = (lambda_weights * per_channel_mse).sum(dim=1).mean()  # scalar

            # Scale to match KD loss magnitude (~1-10 range)
            # L2-norm beta: Σβ²=1, Σβ ≈ √C; λ sum ≈ 0.25·√C
            # weighted is already ~2-10. Scale up by spatial factor.
            _, _, H, W = t_feat.shape
            feat_scale = (H * W) ** 0.5  # ~4 for 4x4, ~8 for 8x8, ~16 for 16x16

            total_feat_loss += weighted * feat_scale
            n_teacher_layers += 1

    if n_teacher_layers > 0:
        total_feat_loss = total_feat_loss / n_teacher_layers

    return total_feat_loss


# ======================================================================
# Training & validation loops
# ======================================================================

def train_one_epoch(epoch, student, teachers, teacher_names,
                    train_loader, optimizer,
                    method, category_weights, beta_values,
                    alpha, beta_weight, T, device,
                    alignment_configs):
    """One epoch of distillation training."""
    student.train()
    for t in teachers.values():
        t.eval()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_ce = AverageMeter()
    losses_kd = AverageMeter()
    losses_feat = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    end = time.time()
    for idx, (images, targets) in enumerate(train_loader):
        data_time.update(time.time() - end)
        images = images.to(device)
        targets = targets.to(device)

        # ---- forward teachers (no grad) ----
        teacher_logits_list = []
        teacher_feats_dict = {}
        with torch.no_grad():
            for t_name in teacher_names:
                feats, logits = teachers[t_name](images, is_feat=True)
                teacher_feats_dict[t_name] = [f.detach() for f in feats]
                teacher_logits_list.append(logits)

        # ---- forward student ----
        student_int_feats, _, logit_s, _ = student(images, is_feat=True)

        # ---- compute losses ----
        # CE loss
        loss_ce = F.cross_entropy(logit_s, targets)

        # KD loss (per method)
        loss_kd, _teacher_w = compute_kd_loss(
            method, logit_s, teacher_logits_list, targets,
            category_weights, T,
        )

        # Feature loss (per method)
        loss_feat = compute_feat_loss(
            method, student_int_feats, teacher_feats_dict,
            targets, category_weights, beta_values,
            student, teacher_names, alignment_configs,
        )

        # Total loss
        loss = loss_ce + alpha * loss_kd + beta_weight * loss_feat

        # ---- backward ----
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # ---- metrics ----
        acc1, acc5 = accuracy(logit_s, targets, topk=(1, 5))

        bs = images.size(0)
        losses.update(loss.item(), bs)
        losses_ce.update(loss_ce.item(), bs)
        losses_kd.update(loss_kd.item(), bs)
        losses_feat.update(loss_feat.item(), bs)
        top1.update(acc1[0].item(), bs)
        top5.update(acc5[0].item(), bs)
        batch_time.update(time.time() - end)
        end = time.time()

        if idx % 50 == 0:
            print(f'  Epoch {epoch:3d} [{idx:4d}/{len(train_loader):4d}] '
                  f'Loss {losses.val:.3f} ({losses.avg:.3f}) '
                  f'CE {losses_ce.avg:.3f} KD {losses_kd.avg:.3f} '
                  f'Feat {losses_feat.avg:.4f} '
                  f'Acc@1 {top1.val:.1f} ({top1.avg:.1f})')

    return top1.avg, losses.avg


@torch.no_grad()
def validate(val_loader, student, device):
    """Validate student model."""
    student.eval()
    top1 = AverageMeter()
    top5 = AverageMeter()
    losses = AverageMeter()

    for images, targets in val_loader:
        images = images.to(device)
        targets = targets.to(device)

        logit_s, _ = student(images, is_feat=False)

        loss = F.cross_entropy(logit_s, targets)
        acc1, acc5 = accuracy(logit_s, targets, topk=(1, 5))

        bs = images.size(0)
        losses.update(loss.item(), bs)
        top1.update(acc1[0].item(), bs)
        top5.update(acc5[0].item(), bs)

    return top1.avg, top5.avg, losses.avg


# ======================================================================
# Main training entry point
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Fine-Grained Multi-Teacher KD Training'
    )
    # Method
    parser.add_argument('--method', type=str, default='ours_cat_feat',
                        choices=['okd', 'average_ensemble', 'demkd',
                                 'ours_cat', 'ours_cat_feat'],
                        help='Distillation method')
    # Dataset
    parser.add_argument('--dataset', type=str, default='cifar100',
                        choices=['cifar100', 'cifar100_lt'],
                        help='Dataset')
    parser.add_argument('--imbalance', type=float, default=100.0,
                        help='Imbalance factor for CIFAR-100-LT')
    # Training
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.05,
                        help='Initial learning rate')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=5e-4,
                        help='Weight decay')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='DataLoader workers')
    # KD hyperparameters
    parser.add_argument('--T', type=float, default=4.0,
                        help='KD temperature')
    parser.add_argument('--alpha', type=float, default=0.9,
                        help='Logits KD loss weight')
    parser.add_argument('--beta', type=float, default=0.5,
                        help='Feature KD loss weight')
    # I/O
    parser.add_argument('--save-dir', type=str, default=None,
                        help='Checkpoint save directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda / cpu)')
    # Teachers
    parser.add_argument('--teachers', nargs='+',
                        default=['resnet32x4', 'vgg13', 'wrn_40_2', 'shufflenetv2'],
                        help='Teacher model names')
    parser.add_argument('--best-teacher', type=str, default='resnet32x4',
                        help='Best single teacher for OKD method')

    args = parser.parse_args()

    # ---- setup ----
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Method: {args.method}')
    print(f'Dataset: {args.dataset}')

    # ---- save dir ----
    if args.save_dir is None:
        args.save_dir = str(Path(__file__).resolve().parent / 'checkpoints' / 'distill')
    save_dir = Path(args.save_dir) / args.method / args.dataset
    if args.dataset == 'cifar100_lt':
        save_dir = save_dir / f'imb{args.imbalance}'
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f'Save dir: {save_dir}')

    # ---- data ----
    train_loader, val_loader, test_loader, class_counts = build_dataset(
        args.dataset, args.imbalance, args.batch_size, args.num_workers,
    )
    print(f'Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, '
          f'Test: {len(test_loader.dataset)}')

    # ---- teachers ----
    # For OKD, use only the best teacher
    if args.method == 'okd':
        teacher_names = [args.best_teacher]
    else:
        teacher_names = list(args.teachers)
    print(f'Teachers: {teacher_names}')

    teachers = build_teachers(teacher_names, device)
    print('Teachers loaded.')

    # ---- student ----
    student = build_student(teacher_names, num_classes=100)
    student.to(device)
    print(f'Student params: {sum(p.numel() for p in student.parameters()) / 1e6:.2f}M')

    # ---- optimizer & scheduler ----
    optimizer = optim.SGD(
        student.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---- category weights ----
    from My.losses.category_weights import CategoryWeights
    category_weights = CategoryWeights(device=device)
    print(f'Category weights loaded: {category_weights.num_classes} x {category_weights.num_teachers}')

    # ---- beta values (for feature KD) ----
    beta_values = None
    alignment_configs = {}
    if args.method == 'ours_cat_feat':
        from My.beta.beta_loader import BetaValues
        from My.teacher.params import TEACHER_STUDENT_ALIGNMENT
        beta_values = BetaValues(device=device)
        alignment_configs = {
            t_name: TEACHER_STUDENT_ALIGNMENT[t_name]
            for t_name in teacher_names
            if t_name in TEACHER_STUDENT_ALIGNMENT
        }
        print(f'Beta values loaded. Aligned teachers: {list(alignment_configs.keys())}')

    # ---- resume ----
    start_epoch = 1
    best_acc = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        student.load_state_dict(ckpt['student'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_acc = ckpt.get('best_acc', 0.0)
        print(f'Resumed from epoch {start_epoch - 1}, best acc: {best_acc:.2f}')

    # ---- training loop ----
    print(f'\n{"="*60}')
    print(f'Starting training: {args.method} on {args.dataset}')
    print(f'alpha={args.alpha}, beta={args.beta}, T={args.T}')
    print(f'{"="*60}\n')

    for epoch in range(start_epoch, args.epochs + 1):
        # ---- train ----
        train_acc, train_loss = train_one_epoch(
            epoch, student, teachers, teacher_names,
            train_loader, optimizer,
            args.method, category_weights, beta_values,
            args.alpha, args.beta, args.T, device,
            alignment_configs,
        )

        # ---- step scheduler ----
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # ---- validate ----
        val_acc, val_acc5, val_loss = validate(val_loader, student, device)

        print(f'Epoch {epoch:3d} | LR {current_lr:.5f} | '
              f'Train Acc {train_acc:.2f} | '
              f'Val Acc {val_acc:.2f} | Val Loss {val_loss:.3f} | '
              f'Best {max(best_acc, val_acc):.2f}')

        # ---- save best ----
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'student': student.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_acc': best_acc,
                'args': vars(args),
            }, save_dir / 'best.pth')
            print(f'  ** Best model saved (acc={best_acc:.2f})')

        # ---- periodic save ----
        if epoch % 50 == 0:
            torch.save({
                'epoch': epoch,
                'student': student.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_acc': best_acc,
            }, save_dir / f'epoch_{epoch}.pth')

    # ---- final test ----
    print(f'\nLoading best checkpoint (val acc={best_acc:.2f})...')
    ckpt = torch.load(save_dir / 'best.pth', map_location=device)
    student.load_state_dict(ckpt['student'])
    test_acc, test_acc5, test_loss = validate(test_loader, student, device)
    print(f'Test Acc@1: {test_acc:.2f}%  Acc@5: {test_acc5:.2f}%  Loss: {test_loss:.4f}')

    # Save results
    result = {
        'method': args.method,
        'dataset': args.dataset,
        'imbalance': args.imbalance,
        'best_val_acc': best_acc,
        'test_acc': test_acc,
        'test_acc5': test_acc5,
        'test_loss': test_loss,
    }
    torch.save(result, save_dir / 'results.pt')
    print(f'Results saved to {save_dir / "results.pt"}')
    print('Done.')


if __name__ == '__main__':
    main()
