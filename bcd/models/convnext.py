"""ConvNeXt-Tiny laid out like resnet.py's ResNetWithAttnPool, so resnet.py's training code can train it.

Attributes layer0 (stem) to layer4 (the four stages, each with the downsampling layer in front of
it; layer4 also ends with the pretrained final LayerNorm), then attn_pool and fc as in resnet.py.
Train with: py -m bcd.models.resnet --arch convnext_tiny ...
"""
import torch.nn as nn
from torchvision import models

from bcd.models.resnet import AttentionPool


class ConvNeXtWithAttnPool(nn.Module):
    """ConvNeXt-Tiny (ImageNet weights) with attention pooling and ResNetWithAttnPool's head."""
    def __init__(self):
        super().__init__()
        base = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        f = base.features
        self.layer0 = f[0]
        self.layer1 = f[1]
        self.layer2 = nn.Sequential(f[2], f[3])
        self.layer3 = nn.Sequential(f[4], f[5])
        self.layer4 = nn.Sequential(f[6], f[7], base.classifier[0])

        in_feat = 768
        self.attn_pool = AttentionPool(in_feat)
        self.fc = nn.Sequential(
            nn.Linear(in_feat, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.55),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 2),
        )

        # Freeze everything except fc and attn_pool
        for p in self.parameters():
            p.requires_grad = False
        for p in self.fc.parameters():
            p.requires_grad = True
        for p in self.attn_pool.parameters():
            p.requires_grad = True

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attn_pool(x)
        return self.fc(x)
