import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d

# ===============================
# DCN Block (with GroupNorm)
# ===============================

class DCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bias=True):
        super(DCNBlock, self).__init__()

        self.kernel_size = kernel_size
        self.padding = padding

        # 1. Offset conv
        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * kernel_size * kernel_size,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=bias
        )

        # 2. DCN
        self.dcn = DeformConv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=False
        )

        # ---- Replace BN with GN ----
        self.norm = nn.GroupNorm(32, out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        offsets = self.offset_conv(x)
        x = self.dcn(x, offsets)
        x = self.norm(x)
        x = self.relu(x)
        return x


# ===============================
# DCN ResBlock (with GroupNorm)
# ===============================

class DCNResBlock(nn.Module):
    def __init__(self, channels):
        super(DCNResBlock, self).__init__()

        self.dcn1 = DCNBlock(channels, channels, kernel_size=3, padding=1)

        self.offset_conv2 = nn.Conv2d(channels, 18, kernel_size=3, padding=1)
        self.dcn2 = DeformConv2d(channels, channels, kernel_size=3, padding=1)

        # ---- Replace BN with GN ----
        self.norm2 = nn.GroupNorm(32, channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.dcn1(x)

        offsets2 = self.offset_conv2(out)
        out = self.dcn2(out, offsets2)

        out = self.norm2(out)

        out = out + identity
        out = self.relu(out)
        return out


# ===============================
# MV Refine Net (DCN Refine)
# ===============================

class MVRefineNet_DCN(nn.Module):
    def __init__(self, in_channels=3, out_channels=2, mid_channels=64, num_blocks=8):
        super(MVRefineNet_DCN, self).__init__()

        # ---- Replace BN with GN ----
        self.inc = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, mid_channels),
            nn.ReLU(inplace=True)
        )

        blocks = []
        for _ in range(num_blocks):
            blocks.append(DCNResBlock(mid_channels))
        self.body = nn.Sequential(*blocks)

        self.outc = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x):
        # x: (B, 3, H, W)

        input_mv = x[:, 0:2, :, :]

        features = self.inc(x)
        features = self.body(features)

        delta_mv = self.outc(features)
        refined_mv = input_mv + delta_mv

        return refined_mv, delta_mv
