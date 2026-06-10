import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2


class StudentNet(nn.Module):
    def __init__(self, num_classes=100, teacher_channels=None):
        super().__init__()
        if teacher_channels is None:
            teacher_channels = [256, 512, 128, 1024]

        backbone = mobilenet_v2(weights=None)
        self.backbone_features = backbone.features
        self.stu_feat_dim = 1280
        self.projs = nn.ModuleList([
            nn.Conv2d(self.stu_feat_dim, ch, kernel_size=1)
            for ch in teacher_channels
        ])
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.stu_feat_dim, num_classes),
        )

    def forward(self, x):
        feat = self.backbone_features(x)
        proj_feats = [proj(feat) for proj in self.projs]
        logits = self.classifier(feat)
        return logits, proj_feats
