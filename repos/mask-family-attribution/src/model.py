from __future__ import annotations

import timm
import torch
import torch.nn as nn


class DualBranchAttributor(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False):
        super().__init__()
        self.backbone_context = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.backbone_masked = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        feat_dim = self.backbone_context.num_features

        if freeze_backbone:
            for p in self.backbone_context.parameters():
                p.requires_grad = False
            for p in self.backbone_masked.parameters():
                p.requires_grad = False

        self.head = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, context: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        f1 = self.backbone_context(context)
        f2 = self.backbone_masked(masked)
        feat = torch.cat([f1, f2], dim=1)
        return self.head(feat)
