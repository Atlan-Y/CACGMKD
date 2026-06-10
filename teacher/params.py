from pathlib import Path

import torch

TEACHER_CONFIGS = {
    'resnet32x4': {
        'dataset': 'CIFAR-100',
        'batch_size': 64,
        'epochs': 240,
        'learning_rate': 0.05,
        'lr_decay_epochs': [150, 180, 210],
        'lr_decay_rate': 0.1,
        'momentum': 0.9,
        'weight_decay': 5e-4,
        'expected_top1': 79.42,
    },
    'vgg13': {
        'dataset': 'CIFAR-100',
        'batch_size': 64,
        'epochs': 240,
        'learning_rate': 0.05,
        'lr_decay_epochs': [150, 180, 210],
        'lr_decay_rate': 0.1,
        'momentum': 0.9,
        'weight_decay': 5e-4,
        'expected_top1': 74.64,
    },
    'wrn_40_2': {
        'dataset': 'CIFAR-100',
        'batch_size': 64,
        'epochs': 240,
        'learning_rate': 0.05,
        'lr_decay_epochs': [150, 180, 210],
        'lr_decay_rate': 0.1,
        'momentum': 0.9,
        'weight_decay': 5e-4,
        'expected_top1': 75.61,
    },
    'shufflenetv2': {
        'dataset': 'CIFAR-100',
        'batch_size': 128,
        'epochs': 300,
        'learning_rate': 0.1,
        'lr_decay_epochs': [150, 225],
        'lr_decay_rate': 0.1,
        'momentum': 0.9,
        'weight_decay': 5e-4,
        'expected_top1': 70.5,
    },
}



_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MY_CHECKPOINT_ROOT = _PROJECT_ROOT / 'My' / 'checkpoints'

TEACHER_WEIGHT_PATHS = {
    'resnet32x4': _MY_CHECKPOINT_ROOT / 'resnet32x4' / 'best.pth',
    'vgg13': _MY_CHECKPOINT_ROOT / 'vgg13' / 'best.pth',
    'wrn_40_2': _MY_CHECKPOINT_ROOT / 'wrn_40_2' / 'best.pth',
    'shufflenetv2': _MY_CHECKPOINT_ROOT / 'shufflenetv2' / 'best.pth',
}


def get_teacher_config(name):
    key = name.lower()
    if key in TEACHER_CONFIGS:
        return TEACHER_CONFIGS[key]
    if name == 'ShuffleV2':
        return TEACHER_CONFIGS['shufflenetv2']
    raise KeyError(name)


def get_teacher_weight_path(name):
    key = name.lower()
    if key == 'shufflev2':
        key = 'shufflenetv2'
    if key in TEACHER_WEIGHT_PATHS:
        return TEACHER_WEIGHT_PATHS[key]
    raise KeyError(name)


def load_teacher_checkpoint(weight_path, map_location='cpu'):
    checkpoint = torch.load(str(weight_path), map_location=map_location, weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ('model', 'state_dict', 'net', 'teacher'):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def load_teacher_weights(model, name, map_location='cpu', strict=True):
    weight_path = get_teacher_weight_path(name)
    if not weight_path.exists():
        raise FileNotFoundError(f'pretrained teacher weight not found: {weight_path}')

    state_dict = load_teacher_checkpoint(weight_path, map_location=map_location)
    model.load_state_dict(state_dict, strict=strict)
    return model, weight_path


def build_teacher(name, num_classes=100, pretrained=True, map_location='cpu', strict=True):
    key = name.lower()
    if key == 'shufflev2':
        key = 'shufflenetv2'

    from .resnet32x4 import resnet32x4
    from .shufflenetv2 import ShuffleV2, shufflenetv2
    from .vgg13 import vgg13_bn
    from .wrn_40_2 import wrn_40_2

    builder_map = {
        'resnet32x4': lambda: resnet32x4(num_classes=num_classes),
        'vgg13': lambda: vgg13_bn(),
        'wrn_40_2': lambda: wrn_40_2(),
        'shufflenetv2': lambda: ShuffleV2(),
        'ShuffleV2': lambda: shufflenetv2(),
    }

    if key not in builder_map:
        raise KeyError(name)

    model = builder_map[key]()
    if pretrained:
        model, _ = load_teacher_weights(model, key, map_location=map_location, strict=strict)
    return model


# ---------------------------------------------------------------------------
# Feature-layer config for distillation (uses RepDistiller models for
# vgg13 / wrn_40_2 / shufflenetv2 which support is_feat=True).
# ---------------------------------------------------------------------------

# Per-teacher feature layer indices to use for intermediate KD.
# Teacher feature shapes (from is_feat=True, 32x32 input):
#   resnet32x4:  f0(32,32,32)  f1(64,32,32)  f2(128,16,16)  f3(256,8,8)  f4(256,)
#   vgg13:       f0(64,32,32)  f1(128,16,16) f2(256,8,8)   f3(512,4,4)  f4(512,4,4) f5(512,)
#   wrn_40_2:    f0(16,32,32)  f1(32,32,32)  f2(64,16,16)  f3(128,8,8)  f4(128,)
#   ShuffleV2:   f0(24,32,32)  f1(116,16,16) f2(232,8,8)   f3(464,4,4)  f4(1024,)

TEACHER_FEAT_LAYERS: dict[str, list[int]] = {
    'resnet32x4':   [2, 3],          # f2(128,16x16), f3(256,8x8)
    'vgg13':        [2, 3],          # f2(256,8x8),   f3(512,4x4)
    'wrn_40_2':     [2, 3],          # f2(64,16x16),  f3(128,8x8)
    'shufflenetv2': [1, 2, 3],       # f1(116,16x16), f2(232,8x8), f3(464,4x4)
}

# Teacher channels for the final-layer (pre-classifier) feature.
# Used for the student's final projection heads.
TEACHER_FINAL_CHANNELS: dict[str, int] = {
    'resnet32x4':   256,
    'vgg13':        512,
    'wrn_40_2':     128,
    'shufflenetv2': 1024,
}

# Alignment between teacher feature index → student stage index.
# MobileNetV2 student stages on 32×32 input (STAGE_BOUNDARIES = [1, 4, 7, 14, 19]):
#   s_idx=0: features[:1]  → 32ch,  16×16
#   s_idx=1: features[1:4] → 24ch,  8×8
#   s_idx=2: features[4:7] → 32ch,  4×4
#   s_idx=3: features[7:14]→ 96ch,  2×2
#   s_idx=4: features[14:] →1280ch, 1×1 (final, used for classifier)

TEACHER_STUDENT_ALIGNMENT: dict[str, list[dict]] = {
    'resnet32x4': [
        {'t_idx': 2, 's_idx': 0, 't_ch': 128, 's_ch': 32},   # 16×16
        {'t_idx': 3, 's_idx': 1, 't_ch': 256, 's_ch': 24},   # 8×8
    ],
    'vgg13': [
        {'t_idx': 2, 's_idx': 1, 't_ch': 256, 's_ch': 24},   # 8×8
        {'t_idx': 3, 's_idx': 2, 't_ch': 512, 's_ch': 32},   # 4×4
    ],
    'wrn_40_2': [
        {'t_idx': 2, 's_idx': 0, 't_ch': 64,  's_ch': 32},   # 16×16
        {'t_idx': 3, 's_idx': 1, 't_ch': 128, 's_ch': 24},   # 8×8
    ],
    'shufflenetv2': [
        {'t_idx': 1, 's_idx': 0, 't_ch': 116, 's_ch': 32},   # 16×16
        {'t_idx': 2, 's_idx': 1, 't_ch': 232, 's_ch': 24},   # 8×8
        {'t_idx': 3, 's_idx': 2, 't_ch': 464, 's_ch': 32},   # 4×4
    ],
}


def build_teacher_with_feat(name, num_classes=100, pretrained=True,
                            map_location='cpu', strict=True):
    """Build teacher model that supports is_feat=True.

    Uses RepDistiller models for vgg13 / wrn_40_2 / ShuffleV2
    (which support is_feat) and My.teacher.resnet32x4 (which
    already supports is_feat).  All load existing My checkpoints.
    """
    import sys
    import os
    _proj_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    if _proj_root not in sys.path:
        sys.path.insert(0, _proj_root)

    key = name.lower()
    if key == 'shufflev2':
        key = 'shufflenetv2'

    if key == 'resnet32x4':
        from My.teacher.resnet32x4 import resnet32x4
        model = resnet32x4(num_classes=num_classes)
    elif key == 'vgg13':
        from RepDistiller.models.vgg import vgg13_bn
        model = vgg13_bn(num_classes=num_classes)
    elif key == 'wrn_40_2':
        from RepDistiller.models.wrn import wrn_40_2
        model = wrn_40_2(num_classes=num_classes)
    elif key in ('shufflenetv2',):
        from RepDistiller.models.ShuffleNetv2 import ShuffleV2
        model = ShuffleV2(num_classes=num_classes)
    else:
        raise KeyError(name)

    if pretrained:
        model, _ = load_teacher_weights(model, key, map_location=map_location,
                                        strict=strict)
    return model
