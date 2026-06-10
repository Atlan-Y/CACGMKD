"""Extended MobileNetV2 student with intermediate feature extraction.

Decomposes torchvision's mobilenet_v2 backbone into stages at each spatial
resolution change, exposing intermediate features for channel-level
feature distillation.

Stages on 32×32 CIFAR input:
  stage0: features[:1]   →  32ch, 16×16
  stage1: features[1:4]  →  24ch,  8×8
  stage2: features[4:7]  →  32ch,  4×4
  stage3: features[7:14] →  96ch,  2×2
  stage4: features[14:]  → 1280ch,  1×1 (final)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2


class StudentNetExtended(nn.Module):
    """MobileNetV2 student with exposed intermediate features and
    per-teacher projection heads for feature distillation.

    Args:
        num_classes: number of output classes (default 100 for CIFAR-100).
        alignment_configs: list of per-teacher alignment entries.
            Each entry is a dict with keys:
                teacher_name, layers: list of dicts with
                {t_idx, s_idx, t_ch, s_ch}.
        final_teacher_channels: dict mapping teacher name → final feature
            channels (for logit-level projection, kept for compatibility).
    """

    # Stage boundaries within torchvision MobileNetV2 features (19 layers)
    STAGE_BOUNDARIES = [1, 4, 7, 14, 19]
    NUM_STAGES = 5  # 0..4
    FINAL_CHANNELS = 1280

    def __init__(
        self,
        num_classes: int = 100,
        alignment_configs: list[dict] | None = None,
        final_teacher_channels: dict[str, int] | None = None,
    ):
        super().__init__()

        backbone = mobilenet_v2(weights=None)
        all_features = backbone.features  # nn.Sequential of 19 layers

        # ---- split into stages ----
        self.stage0 = nn.Sequential(*all_features[:1])    #  32ch, 16×16
        self.stage1 = nn.Sequential(*all_features[1:4])   #  24ch,  8×8
        self.stage2 = nn.Sequential(*all_features[4:7])   #  32ch,  4×4
        self.stage3 = nn.Sequential(*all_features[7:14])  #  96ch,  2×2
        self.stage4 = nn.Sequential(*all_features[14:])   # 1280ch,  1×1

        # ---- classifier ----
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.FINAL_CHANNELS, num_classes),
        )

        # ---- intermediate projection heads ----
        # self.int_projs: ModuleDict, key = '{teacher_name}_l{layer_idx}'
        self.int_projs = nn.ModuleDict()
        self._alignment_configs = alignment_configs or []

        for t_cfg in alignment_configs or []:
            t_name = t_cfg['teacher_name']
            for layer_cfg in t_cfg['layers']:
                s_ch = layer_cfg['s_ch']
                t_ch = layer_cfg['t_ch']
                key = f'{t_name}_l{layer_cfg["t_idx"]}'
                self.int_projs[key] = nn.Conv2d(s_ch, t_ch, kernel_size=1)

        # ---- final projection heads (legacy / logit-level) ----
        self.final_teacher_channels = final_teacher_channels or {}
        self.final_projs = nn.ModuleDict()
        for t_name, t_ch in self.final_teacher_channels.items():
            self.final_projs[t_name] = nn.Conv2d(
                self.FINAL_CHANNELS, t_ch, kernel_size=1,
            )

    def forward(self, x, is_feat: bool = False):
        """Forward pass.

        Args:
            x: input tensor (B, 3, H, W).
            is_feat: if True, return intermediate features.

        Returns:
            If is_feat=False: (logits, projected_final_feats_dict)
            If is_feat=True:  (intermediate_feats_list, final_feat,
                               logits, projected_final_feats_dict)
        """
        f0 = self.stage0(x)       # (B,  32, 16, 16)
        f1 = self.stage1(f0)      # (B,  24,  8,  8)
        f2 = self.stage2(f1)      # (B,  32,  4,  4)
        f3 = self.stage3(f2)      # (B,  96,  2,  2)
        f4 = self.stage4(f3)      # (B,1280,  1,  1)

        intermediate_feats = [f0, f1, f2, f3, f4]

        logits = self.classifier(f4)

        # Final projections (from 1280-dim last feature to teacher dims)
        proj_feats = {}
        for t_name, proj in self.final_projs.items():
            proj_feats[t_name] = proj(f4)

        if is_feat:
            return intermediate_feats, f4, logits, proj_feats
        return logits, proj_feats

    def get_stage_feature(self, stage_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Run forward up to a specific stage and return its output."""
        stages = [self.stage0, self.stage1, self.stage2, self.stage3, self.stage4]
        feat = x
        for i in range(stage_idx + 1):
            feat = stages[i](feat)
        return feat

    @property
    def feat_stage_channels(self) -> list[int]:
        """Channel counts for each stage output (0..4)."""
        return [32, 24, 32, 96, self.FINAL_CHANNELS]
