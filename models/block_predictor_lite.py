# -*- coding: utf-8 -*-
"""
A lightweight, edge‑aware MV predictor designed for H.264 block‑level motion‑vector extrapolation.

Key differences vs. the original `BlockMVPredictor`:
---------------------------------------------------
1. **Shallower encoder** (`MVEncoderLite`) with only two strided stages → smaller receptive field & fewer parameters.
2. **Depthwise‑separable windowed convolution head** (`BoundaryAwareHead`) instead of a global MLP, so each block
   sees its local neighbourhood while keeping computation low.
3. **Boundary gating** using the gradient magnitude of the (coarse) MV field to preserve sharp changes at object
   borders and avoid over‑smooth predictions.
4. **Edge‑weighted Charbonnier + gradient loss** (`EdgeAwareLoss`) that penalises errors more strongly around high
   MV‑gradient regions.

The model is fully self‑contained except for `LocalShiftAligner_Q2P`, which is imported from the existing
`block_predictor.py`. If the aligner file is moved or renamed, adjust the import accordingly.

Author: Doki  (2025‑07‑28)
"""
from __future__ import annotations
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------------------------------------------
# 1. Utility layers
# -------------------------------------------------------------
class DepthwiseSeparableConv(nn.Module):
    """DW‑conv 3×3 + PW‑conv 1×1, ReLU in‑between."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.act(self.dw(x)))


def sobel_conv() -> nn.Conv2d:
    """Fixed Sobel filter for gradient magnitude (x & y)."""
    k = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
    kernel = torch.stack([k, k.T]) / 8  # 2×3×3
    conv = nn.Conv2d(1, 2, 3, padding=1, bias=False)
    conv.weight.data.copy_(kernel.unsqueeze(1))
    conv.requires_grad_(False)
    return conv

# -------------------------------------------------------------
# 2. Encoder (shallow UNet‑ish)
# -------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MVEncoderLite(nn.Module):
    """2‑level UNet‑lite. Output stride = 4."""

    def __init__(self, in_ch: int = 2, base_ch: int = 32):
        super().__init__()
        c = base_ch
        self.conv1 = DoubleConv(in_ch, c)
        self.down = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)  # ↓2
        self.conv2 = DoubleConv(c * 2, c * 2)
        self.up = nn.ConvTranspose2d(c * 2, c, 2, stride=2)  # ↑2
        self.out = nn.Conv2d(c * 2, c, 3, padding=1)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(self.down(x1))
        x_up = self.up(x2)
        return self.out(torch.cat([x_up, x1], 1))  # [B, c, H, W]

# -------------------------------------------------------------
# 3. Boundary‑aware prediction head
# -------------------------------------------------------------
class BoundaryAwareHead(nn.Module):
    """Stack of depthwise‑separable convs with optional boundary gating."""

    def __init__(self, channels: int, num_layers: int = 3):
        super().__init__()
        self.convs = nn.Sequential(*[DepthwiseSeparableConv(channels) for _ in range(num_layers)])
        self.proj = nn.Conv2d(channels, 2, 1)
        self.edge_conv = sobel_conv()
        self.gate = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # Feature enhancement
        out = self.convs(feat)
        raw_mv = self.proj(out)

        # Boundary gating (edge‑aware fusion)
        # Compute gradient magnitude on the *coarse* MV estimate (detach to avoid trivial zero)
        grad = self.edge_conv(raw_mv[:, :1].detach())  # use x‑component as proxy
        gate = self.gate(grad)
        return raw_mv * gate + raw_mv.detach() * (1.0 - gate)


import math

class LocalShiftAligner_Q2P(nn.Module):
    """
    从“源块 q”附近采样候选，再把融合后的特征写到“目标块 p_star”。
    输入特征/ MV 分辨率 = H/4 × W/4。
    - prev_feat:  前帧 UNet 特征 (B,C,h,w)
    - prev_mv  :  前帧后向 MV (B,2,h,w)   --> 转前向/网格单位
    - block_size_pix: 原图像素级块尺寸 (如 16/8/4)

    返回：
      aligned_feat_pix: [B,C,H,W]
      aligned_blk_curr: [B,C,Ly,Lx]   （当前帧块网格上的对齐结果）
      weight:           [B,S,Ly,Lx]   （每个源块对 25 候选的权重）
    """
    def __init__(self, in_ch, radius=2, scale=4):
        super().__init__()
        self.r = radius
        self.num_shifts = (2*radius+1)**2
        self.scale = scale
        self.norm = 1.0 / math.sqrt(in_ch)  # dot-product scale

    @staticmethod
    def _pool_blocks_grid(feat, Kg):
        return F.avg_pool2d(feat, kernel_size=Kg, stride=Kg)

    @staticmethod
    def _block_grid(h, w, Kg, device):
        Ly, Lx = h // Kg, w // Kg
        gy = torch.arange(Ly, device=device)
        gx = torch.arange(Lx, device=device)
        yy, xx = torch.meshgrid(gy, gx, indexing='ij')
        return yy, xx, Ly, Lx

    def forward(self, prev_feat, prev_mv, block_size_pix):
        """
        prev_feat : [B,C,h,w]   (H/4, W/4 网格分辨率)
        prev_mv   : [B,2,h,w]   后向MV(像素单位)；内部会转成前向/网格单位
        block_size_pix : 块尺寸(像素)，如16/8/4
        return:
            aligned_grid : [B,C,h,w]   （块结果上采样到网格分辨率）
            out_blk      : [B,C,Ly,Lx] （当前帧块网格上的对齐特征）
            weight       : [B,S,Ly,Lx] （25个候选的权重）
            norm_blk     : [B,1,Ly,Lx] （写入次数，可视化洞用）
        """
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)

        B, C, h, w = prev_feat.shape
        s  = self.scale
        Kg = block_size_pix // s
        assert block_size_pix % s == 0, "block_size_pix 必须是 scale 的倍数"
        # 0) MV: backward(pixel) -> forward(grid)
        mv_grid = -prev_mv / s  # [B,2,h,w]

        # 1) block 网格 & 池化为源块特征
        yy_blk, xx_blk, Ly, Lx = self._block_grid(h, w, Kg, prev_feat.device)
        L = Ly * Lx
        src_blk = self._pool_blocks_grid(prev_feat, Kg)   # [B,C,Ly,Lx]
        mv_blk  = self._pool_blocks_grid(mv_grid,  Kg)    # [B,2,Ly,Lx]
        dx, dy  = mv_blk[:, 0], mv_blk[:, 1]              # [B,Ly,Lx] 网格位移

        # 源块 q 左上角网格坐标
        qx = (xx_blk * Kg).unsqueeze(0).expand(B, -1, -1)
        qy = (yy_blk * Kg).unsqueeze(0).expand(B, -1, -1)

        # 目标块 p* 左上角网格坐标 & 索引
        px_star = (qx + dx).clamp(0, w - Kg)
        py_star = (qy + dy).clamp(0, h - Kg)
        #ix_star_raw = (px_star // Kg).long().clamp(0, Lx - 1)
        #iy_star_raw = (py_star // Kg).long().clamp(0, Ly - 1)
        ix_star_raw = ((px_star / Kg).round()).long().clamp(0, Lx-1)
        iy_star_raw = ((py_star / Kg).round()).long().clamp(0, Ly-1)

        # 有效性（如果需要可换成更严格的 mask）
        mv_valid_pix = (prev_mv.abs().sum(1) > 0)                          # [B,h,w]
        mv_valid_blk = F.avg_pool2d(mv_valid_pix.float(), Kg, Kg) > 0.5    # [B,1,Ly,Lx]
        has_coarse   = mv_valid_blk.squeeze(1)                              # [B,Ly,Lx]

        # fallback：无效就用自身块
        ix_fb = xx_blk.unsqueeze(0).expand_as(ix_star_raw)
        iy_fb = yy_blk.unsqueeze(0).expand_as(iy_star_raw)
        ix_star = torch.where(has_coarse, ix_star_raw, ix_fb)
        iy_star = torch.where(has_coarse, iy_star_raw, iy_fb)
        dst_idx = (iy_star * Lx + ix_star).view(B, -1)   # [B,L]
        #0.6470 ms
        # 2) q 附近收集候选
        #start_time.record()
        r = self.r
        shifts = [(dy_b, dx_b) for dy_b in range(-r, r + 1)
                            for dx_b in range(-r, r + 1)]  # S = (2r+1)^2

        src_blk_flat = src_blk.flatten(2)                   # [B,C,L]
        src_idx_lin  = (yy_blk * Lx + xx_blk).view(1, -1).expand(B, -1)  # [B,L]

        cand_idx_list = []
        for dy_b, dx_b in shifts:
            iy_q = (yy_blk + dy_b).clamp(0, Ly - 1)
            ix_q = (xx_blk + dx_b).clamp(0, Lx - 1)
            lin = (iy_q * Lx + ix_q).view(1, -1).expand(B, -1)  # [B,L]
            cand_idx_list.append(lin)
        cand_idx = torch.stack(cand_idx_list, dim=0)           # [S,B,L]

        # gather 候选特征
        cand_feat = torch.stack([
            torch.gather(src_blk_flat, 2,
                        cand_idx[s].unsqueeze(1).expand(-1, C, -1))
            for s in range(self.num_shifts)
        ], dim=0)                                              # [S,B,C,L]


        cand_feat = cand_feat.permute(1, 0, 2, 3).contiguous() # [B,S,C,L]
        assert cand_feat.shape[-1] == L, f"{cand_feat.shape[-1]} != {L}"
        cand_feat = cand_feat.view(B, self.num_shifts, C, Ly, Lx)  # [B,S,C,Ly,Lx]

        # Query = q 自身特征
        q_feat = torch.gather(src_blk_flat, 2,
                            src_idx_lin.unsqueeze(1).expand(-1, C, -1)).view(B, C, Ly, Lx)

        #end_time.record()
        #torch.cuda.synchronize()
        #print(f" q 附近收集候选: {start_time.elapsed_time(end_time):.4f} ms")
        # 3) 点积 + softmax
        #start_time.record()
        score  = (q_feat.unsqueeze(1) * cand_feat).sum(dim=2) * self.norm   # [B,S,Ly,Lx]
        weight = torch.softmax(score, dim=1)                                 # [B,S,Ly,Lx]
        fused_q = (weight.unsqueeze(2) * cand_feat).sum(dim=1)               # [B,C,Ly,Lx]

        # 4) scatter_add 到目标块
        out_blk  = torch.zeros_like(src_blk)                 # [B,C,Ly,Lx]
        norm_blk = torch.zeros(B, 1, Ly, Lx, device=src_blk.device)

        fused_q_flat = fused_q.flatten(2)                    # [B,C,L]
        dst_idx_exp  = dst_idx.unsqueeze(1).expand(-1, C, -1)  # [B,C,L]

        out_blk  = out_blk.view(B, C, L)
        norm_blk = norm_blk.view(B, 1, L)

        out_blk.scatter_add_(2, dst_idx_exp, fused_q_flat)
        norm_blk.scatter_add_(2, dst_idx.unsqueeze(1),
                            torch.ones(B, 1, L, device=out_blk.device, dtype=out_blk.dtype))

        out_blk  = (out_blk / (norm_blk + 1e-6)).view(B, C, Ly, Lx)
        norm_blk = norm_blk.view(B, 1, Ly, Lx)

        #end_time.record()
        #torch.cuda.synchronize()
        #print(f" 点积 + softmax: {start_time.elapsed_time(end_time):.4f} ms")

        # 洞填补：用源块顶上
        holes_blk = (norm_blk.squeeze(1) == 0)                # [B,Ly,Lx]
        if holes_blk.any():
            out_blk = torch.where(holes_blk.unsqueeze(1), src_blk, out_blk)

        # 5) 上采样回网格分辨率
        #aligned_grid = out_blk.repeat_interleave(Kg, 2).repeat_interleave(Kg, 3)  # [B,C,h,w]
        aligned_grid = F.interpolate(out_blk, scale_factor=Kg, mode='nearest')

        # 如需原始像素，再 repeat_interleave(s, 2/3)

        return aligned_grid, out_blk, weight, norm_blk

class LightMVPredictor(nn.Module):
    """End‑to‑end lightweight predictor."""

    def __init__(self, mv_channels: int = 2, base_ch: int = 32):
        super().__init__()
        self.enc = MVEncoderLite(mv_channels, base_ch)
        self.align = LocalShiftAligner_Q2P(in_ch=base_ch, radius=2, scale=4)
        self.head = BoundaryAwareHead(base_ch)

    def forward(self, prev_mv: torch.Tensor) -> torch.Tensor:
        # prev_mv: [B,2,H,W] (backward pixel MV of previous frame)
        #start_time = torch.cuda.Event(enable_timing=True)
        #end_time = torch.cuda.Event(enable_timing=True)
        feat = self.enc(prev_mv)

        #start_time.record()
        aligned_feat, *_ = self.align(feat, prev_mv, block_size_pix=4)
        #end_time.record()
        #torch.cuda.synchronize()
        #print(f"Aligner time: {start_time.elapsed_time(end_time):.4f} ms")

        mv = self.head(aligned_feat)
        return mv  # [B,2,H,W]

'''
class LocalShiftAligner_Q2P(nn.Module):
    def __init__(self, in_ch, radius=2, scale=4):
        super().__init__()
        self.r = radius
        self.num_shifts = (2 * radius + 1) ** 2
        self.scale = scale
        self.norm = 1.0 / math.sqrt(in_ch)  # dot-product scale

    @staticmethod
    def _pool_blocks_grid(feat, Kg):
        return F.avg_pool2d(feat, kernel_size=Kg, stride=Kg)

    @staticmethod
    def _block_grid(h, w, Kg, device):
        Ly, Lx = h // Kg, w // Kg
        gy = torch.arange(Ly, device=device)
        gx = torch.arange(Lx, device=device)
        yy, xx = torch.meshgrid(gy, gx, indexing='ij')
        return yy, xx, Ly, Lx

    def forward(self, prev_feat, prev_mv, block_size_pix):
        """
        prev_feat : [B,C,h,w]   (H/4, W/4 网格分辨率)
        prev_mv   : [B,2,h,w]   后向MV(像素单位)；内部会转成前向/网格单位
        block_size_pix : 块尺寸(像素)，如16/8/4
        return:
            aligned_grid : [B,C,h,w]   （块结果上采样到网格分辨率）
            out_blk      : [B,C,Ly,Lx] （当前帧块网格上的对齐特征）
            weight       : [B,S,Ly,Lx] （S个候选的权重）
            norm_blk     : [B,1,Ly,Lx] （写入次数，可视化用）
        """
        B, C, h, w = prev_feat.shape
        s  = self.scale
        Kg = block_size_pix // s
        assert block_size_pix % s == 0, "block_size_pix 必须是 scale 的倍数"

        # 0) MV: backward(pixel) -> forward(grid)
        mv_grid = -prev_mv / s  # [B,2,h,w]

        # 1) block 网格 & 池化为源块特征
        yy_blk, xx_blk, Ly, Lx = self._block_grid(h, w, Kg, prev_feat.device)
        L = Ly * Lx
        src_blk = self._pool_blocks_grid(prev_feat, Kg)   # [B,C,Ly,Lx]
        mv_blk  = self._pool_blocks_grid(mv_grid,  Kg)    # [B,2,Ly,Lx]
        dx, dy  = mv_blk[:, 0], mv_blk[:, 1]              # [B,Ly,Lx] 网格位移

        # 源块 q 左上角网格坐标
        qx = (xx_blk * Kg).unsqueeze(0).expand(B, -1, -1)
        qy = (yy_blk * Kg).unsqueeze(0).expand(B, -1, -1)

        # 目标块 p* 左上角网格坐标 & 索引（四舍五入到最近块）
        px_star = (qx + dx).clamp(0, w - Kg)
        py_star = (qy + dy).clamp(0, h - Kg)
        ix_star_raw = ((px_star / Kg).round()).long().clamp(0, Lx - 1)
        iy_star_raw = ((py_star / Kg).round()).long().clamp(0, Ly - 1)

        # 有效性
        mv_valid_pix = (prev_mv.abs().sum(1) > 0)                       # [B,h,w]
        mv_valid_blk = F.avg_pool2d(mv_valid_pix.float(), Kg, Kg) > 0.5 # [B,1,Ly,Lx]
        has_coarse   = mv_valid_blk.squeeze(1)                           # [B,Ly,Lx]

        # fallback：无效就用自身块
        ix_fb = xx_blk.unsqueeze(0).expand_as(ix_star_raw)
        iy_fb = yy_blk.unsqueeze(0).expand_as(iy_star_raw)
        ix_star = torch.where(has_coarse, ix_star_raw, ix_fb)
        iy_star = torch.where(has_coarse, iy_star_raw, iy_fb)
        dst_idx = (iy_star * Lx + ix_star).view(B, -1)   # [B,L]

        # 2) q 附近收集候选 —— 关键改动：S 次 gather → 一次 unfold（im2col）
        r = self.r
        # 以块网格为“图像”，在其上取 (2r+1)x(2r+1) 的邻域窗口（边界 replicate 等价于你原来的 clamp）
        # src_blk: [B,C,Ly,Lx]
        src_blk_pad = F.pad(src_blk, (r, r, r, r), mode='replicate')     # [B,C,Ly+2r,Lx+2r]
        # unfold 输出 [B, C*(2r+1)^2, L]，其中 L = Ly*Lx
        patches = F.unfold(src_blk_pad, kernel_size=2*r+1, stride=1)     # [B, C*S, L]
        # 变形为 [B,S,C,Ly,Lx]，避免大 permute+contiguous 拷贝
        cand_feat = patches.view(B, C, self.num_shifts, Ly * Lx)         # [B,C,S,L]
        cand_feat = cand_feat.permute(0, 2, 1, 3).reshape(B, self.num_shifts, C, Ly, Lx)

        # Query = q 自身特征（等价于你原来的按 src_idx_lin gather）
        q_feat = src_blk  # [B,C,Ly,Lx]

        # 3) 点积 + softmax —— 关键改动：逐元素乘法+sum → bmm 路线，减少中间物化

        # [B,S,C,Ly,Lx] / [B,C,Ly,Lx] -> [B*L, S, C] / [B*L, C]
        cand_flat = cand_feat.permute(0, 3, 4, 1, 2).reshape(B * L, self.num_shifts, C)
        q_flat    = q_feat.permute(0, 2, 3, 1).reshape(B * L, C)

        # score: [B*L, S]
        score_flat = torch.bmm(cand_flat, q_flat.unsqueeze(2)).squeeze(2) * self.norm
        weight_flat = torch.softmax(score_flat, dim=1)                    # [B*L, S]

        # 融合： [B*L, 1, C] -> [B,C,Ly,Lx]
        fused_flat = torch.bmm(weight_flat.unsqueeze(1), cand_flat).squeeze(1)  # [B*L, C]
        fused_q    = fused_flat.view(B, Ly, Lx, C).permute(0, 3, 1, 2).contiguous()  # [B,C,Ly,Lx]

        # 回传权重为 [B,S,Ly,Lx]
        weight = weight_flat.view(B, Ly, Lx, self.num_shifts).permute(0, 3, 1, 2).contiguous()

        # 4) scatter_add 到目标块（保持原语义：均值写入）
        out_blk  = torch.zeros_like(src_blk)                 # [B,C,Ly,Lx]
        norm_blk = torch.zeros(B, 1, Ly, Lx, device=src_blk.device)

        fused_q_flat = fused_q.view(B, C, L)                 # [B,C,L]
        dst_idx_exp  = dst_idx.unsqueeze(1).expand(-1, C, -1)  # [B,C,L]

        out_blk  = out_blk.view(B, C, L)
        norm_blk = norm_blk.view(B, 1, L)

        out_blk.scatter_add_(2, dst_idx_exp, fused_q_flat)
        norm_blk.scatter_add_(2, dst_idx.unsqueeze(1),
                              torch.ones(B, 1, L, device=out_blk.device, dtype=out_blk.dtype))

        out_blk  = (out_blk / (norm_blk + 1e-6)).view(B, C, Ly, Lx)
        norm_blk = norm_blk.view(B, 1, Ly, Lx)

        # 洞填补：用源块顶上（保持原逻辑）
        holes_blk = (norm_blk.squeeze(1) == 0)                # [B,Ly,Lx]
        if holes_blk.any():
            out_blk = torch.where(holes_blk.unsqueeze(1), src_blk, out_blk)

        # 5) 上采样回网格分辨率（保持原逻辑）
        aligned_grid = F.interpolate(out_blk, scale_factor=Kg, mode='nearest')  # [B,C,h,w]

        return aligned_grid, out_blk, weight, norm_blk
'''

