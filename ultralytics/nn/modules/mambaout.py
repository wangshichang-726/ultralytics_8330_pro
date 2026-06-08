# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""MambaOut Gated CNN Block modules.

GatedCNNBlock is a CNN building block that uses a gating mechanism inspired by Mamba SSMs,
implemented purely with convolutions. Reference: https://arxiv.org/abs/2405.07992
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("GatedCNNBlock",)


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample for residual blocks."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class LayerNormGeneral(nn.Module):
    """Generalized LayerNorm for flexible affine shapes and normalized dimensions.

    For BCHW input: affine_shape=(C, 1, 1), normalized_dim=(1, 2, 3)
    This is equivalent to GroupNorm(num_groups=1) with scale and bias.
    """

    def __init__(self, affine_shape, normalized_dim=(1,), eps=1e-6):
        super().__init__()
        self.normalized_dim = normalized_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(affine_shape))
        self.bias = nn.Parameter(torch.zeros(affine_shape))

    def forward(self, x):
        mean = x.mean(self.normalized_dim, keepdim=True)
        var = (x - mean).pow(2).mean(self.normalized_dim, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class GatedCNNBlock(nn.Module):
    """Gated CNN Block from MambaOut, adapted for BCHW format.

    A channel-preserving block that uses expansion, gating, partial depthwise
    convolution, and a residual connection. Replaces C3k2 in YOLO architectures.

    Args:
        c1: Input channels (from parse_model, accepted for compatibility).
        c2: Output / working channels (scaled by width_multiple).
        kernel_size: Depthwise convolution kernel size. Default 7.
        conv_ratio: Fraction of input channels routed through depthwise conv.
            Default 1.0 (all channels through conv).
        expansion_ratio: Channel expansion factor. Default 8/3.
        act_layer: Activation for the gate. Default nn.GELU.
        drop_path_rate: Stochastic depth drop probability. Default 0.0.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        kernel_size: int = 7,
        conv_ratio: float = 1.0,
        expansion_ratio: float = 8 / 3,
        act_layer: type[nn.Module] = nn.GELU,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        dim = c2
        hidden = int(expansion_ratio * dim)
        self.hidden = hidden
        conv_channels = int(conv_ratio * dim)
        self.conv_channels = conv_channels
        self.has_proj = c1 != c2

        self.proj = nn.Conv2d(c1, dim, 1) if self.has_proj else nn.Identity()
        self.norm = LayerNormGeneral(
            affine_shape=(dim, 1, 1), normalized_dim=(1, 2, 3), eps=1e-6
        )
        self.fc1 = nn.Conv2d(dim, hidden * 2, 1)
        self.act = act_layer()
        self.split_indices = (hidden, hidden - conv_channels, conv_channels)
        self.conv = nn.Conv2d(
            conv_channels, conv_channels, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=conv_channels,
        )
        self.fc2 = nn.Conv2d(hidden, dim, 1)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        shortcut = x
        x = self.norm(x)
        g, i, c = torch.split(self.fc1(x), self.split_indices, dim=1)
        c = self.conv(c)
        x = self.fc2(self.act(g) * torch.cat((i, c), dim=1))
        return shortcut + self.drop_path(x)
