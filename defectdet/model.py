"""A small CNN: a convolutional backbone and a replaceable classification head.

The backbone is kept separate so it can be pretrained on one task and
reused for another (see pretrain.py), the same pattern as fine-tuning a
ResNet: keep the feature extractor, swap the head.
"""
from __future__ import annotations

import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Backbone(nn.Module):
    """64x64x1 -> 8x8x64 feature map -> 128-d vector (global average + max pool).

    A defect covers about 1-2% of the patch, so a plain average pool washes it
    out; the max pool keeps the strongest local response.
    """

    def __init__(self, widths=(16, 32, 64)):
        super().__init__()
        chans = (1, *widths)
        self.blocks = nn.Sequential(*[conv_block(a, b) for a, b in zip(chans, chans[1:])])
        self.out_dim = 2 * widths[-1]

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.feature_map(x)
        return torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)


class DefectNet(nn.Module):
    def __init__(self, n_classes: int = 4, backbone: Backbone | None = None, dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone or Backbone()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.out_dim, n_classes))
        self.frozen_blocks = 0

    def freeze(self, n_blocks: int) -> list[nn.Parameter]:
        """Fix the first n backbone blocks; return the parameters left to train."""
        self.frozen_blocks = n_blocks
        for block in list(self.backbone.blocks)[:n_blocks]:
            for p in block.parameters():
                p.requires_grad = False
        self.train(self.training)
        return [p for p in self.parameters() if p.requires_grad]

    def train(self, mode: bool = True) -> "DefectNet":
        # Frozen blocks stay in eval mode: otherwise their BatchNorm running
        # statistics keep updating on the new data even though the weights don't.
        super().train(mode)
        for block in list(self.backbone.blocks)[:self.frozen_blocks]:
            block.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
