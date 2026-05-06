import torch
import torch.nn as nn
import torch.nn.functional as F
import time
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class MVEncoder(nn.Module):
    def __init__(self, in_channels=2, base_channels=32):
        super().__init__()
        self.down1 = DoubleConv(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base_channels * 4, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(base_channels * 2, base_channels)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        bn = self.bottleneck(self.pool3(d3))
        up3 = self.up3(bn)
        up3 = self.conv3(torch.cat([up3, d3], dim=1))
        up2 = self.up2(up3)
        up2 = self.conv2(torch.cat([up2, d2], dim=1))
        up1 = self.up1(up2)
        out = self.conv1(torch.cat([up1, d1], dim=1))
        return out  # [B, C, H, W]

class BlockAggregator(nn.Module):
    def __init__(self, in_channels=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, features, grain_map=None):
        """
        对每个像素位置的特征向量使用 MLP 进行预测，输出对应的运动矢量。
        输入:
            features: Tensor, shape [B, C, H, W]
            grain_map: 未使用，可留作后续扩展
        输出:
            output_mv: Tensor, shape [B, 2, H, W]
        """
        B, C, H, W = features.shape
        device = features.device

        # 1. 将特征从 [B, C, H, W] 转为 [B*H*W, C]
        feat_flat = features.permute(0, 2, 3, 1).reshape(-1, C)

        # 2. MLP 预测，得到 [B*H*W, 2]
        mv_flat = self.mlp(feat_flat)

        # 3. 重塑为 [B, H, W, 2]
        mv = mv_flat.view(B, H, W, 2)

        # 4. 调整维度到 [B, 2, H, W]
        output_mv = mv.permute(0, 3, 1, 2).contiguous()
        return output_mv


class LocalShiftAlignerGrid(nn.Module):
    """
    输入特征/ MV 分辨率 = H/4 × W/4（每点=4×4 像素块）
    仅负责学习偏移并输出对齐后的特征（块级 + 像素级）。
    
    参数:
        in_ch  : 通道数
        radius : 小窗口半径 (r=2 -> 5x5 候选)
        scale  : 下采样比例(=4). 一个网格像素 = scale×scale 原图像素
    """
    def __init__(self, in_ch: int, radius: int = 2, scale: int = 4):
        super().__init__()
        self.radius = radius
        self.num_shifts = (2*radius + 1)**2
        self.scale = scale
        self.norm = 1.0 / math.sqrt(in_ch)  # for dot-product

    @staticmethod
    def _block_grid(h: int, w: int, Kg: int, device):
        Ly, Lx = h // Kg, w // Kg
        gy = torch.arange(Ly, device=device)
        gx = torch.arange(Lx, device=device)
        yy, xx = torch.meshgrid(gy, gx, indexing='ij')  # [Ly,Lx]
        return yy, xx, Ly, Lx

    @staticmethod
    def _pool_blocks_grid(feat: torch.Tensor, Kg: int) -> torch.Tensor:
        # feat: [B,C,h,w], Kg: block size in grid units
        return F.avg_pool2d(feat, kernel_size=Kg, stride=Kg)

    def forward(self,
                prev_feat: torch.Tensor,   # [B,C,h,w]
                prev_mv  : torch.Tensor,   # [B,2,h,w]  后向MV(像素单位)
                block_size_pix: int        # 以原图像素为单位的块尺寸 (如16/8/4)
                ):
        B, C, h, w = prev_feat.shape
        device = prev_feat.device
        s = self.scale

        # -------- 0) 参数换算 --------
        Kg = block_size_pix // s         # 块在网格上的尺寸
        assert block_size_pix % s == 0, "block_size_pix must be divisible by scale=4"
        # MV：后向 -> 前向；像素 -> 网格
        mv_grid = -prev_mv / s           # [B,2,h,w]

        # -------- 1) 块网格 & 池化 --------
        yy_blk, xx_blk, Ly, Lx = self._block_grid(h, w, Kg, device)
        L = Ly * Lx
        prev_blk = self._pool_blocks_grid(prev_feat, Kg)        # [B,C,Ly,Lx]
        mv_blk   = self._pool_blocks_grid(mv_grid,   Kg)        # [B,2,Ly,Lx]
        dx, dy   = mv_blk[:,0], mv_blk[:,1]                     # 网格单位位移

        # -------- 2) 粗落点 (网格坐标) --------
        qx = (xx_blk * Kg).unsqueeze(0).expand(B, -1, -1)       # 源块左上角网格坐标
        qy = (yy_blk * Kg).unsqueeze(0).expand(B, -1, -1)
        px_star = (qx + dx).clamp(0, w - Kg)
        py_star = (qy + dy).clamp(0, h - Kg)

        # 1. 先得到“粗定位”的索引
        ix_star_raw = (px_star // Kg).long().clamp(0, Lx - 1)   # [B,Ly,Lx]
        iy_star_raw = (py_star // Kg).long().clamp(0, Ly - 1)   # [B,Ly,Lx]

        # 2. 计算哪些块有有效粗落点（has_coarse）
        mv_valid_pix = (prev_mv.abs().sum(1) > 0)                          # [B,h,w]
        mv_valid_blk = F.avg_pool2d(mv_valid_pix.float(), Kg, Kg) > 0.5    # [B,1,Ly,Lx]
        inside = torch.ones_like(ix_star_raw, dtype=torch.bool)            # px_star 已经 clamp，其实都在内
        has_coarse = (mv_valid_blk.squeeze(1) & inside)                    # [B,Ly,Lx]

        # 3. fallback 索引（就用源块自身）
        ix_fb = xx_blk.unsqueeze(0).expand_as(ix_star_raw)                  # [B,Ly,Lx]
        iy_fb = yy_blk.unsqueeze(0).expand_as(iy_star_raw)

        # 4. 用 torch.where 选择
        ix_star = torch.where(has_coarse, ix_star_raw, ix_fb)
        iy_star = torch.where(has_coarse, iy_star_raw, iy_fb)

        # -------- 3) 候选索引 (局部窗口) --------
        r = self.radius
        shifts = [(dy_b, dx_b) for dy_b in range(-r, r+1)
                              for dx_b in range(-r, r+1)]
        cand_idx = []
        for (dy_b, dx_b) in shifts:
            iy = (iy_star + dy_b).clamp(0, Ly-1)
            ix = (ix_star + dx_b).clamp(0, Lx-1)
            cand_idx.append((iy * Lx + ix).view(B, -1))
        cand_idx = torch.stack(cand_idx, dim=0)                 # [S,B,L]

        # -------- 4) 取候选块特征 --------
        prev_blk_flat = prev_blk.view(B, C, L)                  # [B,C,L]
        cand_feat = torch.stack([
            torch.gather(prev_blk_flat, 2,
                         cand_idx[s].unsqueeze(1).expand(-1, C, -1))
            for s in range(self.num_shifts)
        ], dim=0)                                               # [S,B,C,L]
        cand_feat = cand_feat.permute(1,0,2,3).view(B, self.num_shifts, C, Ly, Lx)  # [B,S,C,Ly,Lx]

        # Query = 源块自身特征
        q_idx = (yy_blk * Lx + xx_blk).view(1, -1).expand(B, -1) # [B,L]
        q_feat = torch.gather(prev_blk_flat, 2,
                              q_idx.unsqueeze(1).expand(-1, C, -1)).view(B, C, Ly, Lx)

        # -------- 5) 自相关 -> 权重 --------
        # [B,1,C,Ly,Lx] * [B,S,C,Ly,Lx] -> [B,S,Ly,Lx]
        score = (q_feat.unsqueeze(1) * cand_feat).sum(dim=2) * self.norm
        weight = torch.softmax(score, dim=1)                    # [B,S,Ly,Lx]

        # 融合
        aligned_blk = (weight.unsqueeze(2) * cand_feat).sum(dim=1)  # [B,C,Ly,Lx]

        # -------- 6) 上采样回像素 --------
        # 先从块到网格像素：repeat_interleave(Kg)
        aligned_grid = aligned_blk.repeat_interleave(Kg, 2).repeat_interleave(Kg, 3)  # [B,C,h,w]
        # 再从网格到原图像素：repeat_interleave(scale)
        #aligned_feat = aligned_grid.repeat_interleave(s, 2).repeat_interleave(s, 3)   # [B,C,H,W]
        return aligned_grid, aligned_blk, weight, mv_grid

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

        # 2) q 附近收集候选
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

        # 3) 点积 + softmax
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

        # 洞填补：用源块顶上
        holes_blk = (norm_blk.squeeze(1) == 0)                # [B,Ly,Lx]
        if holes_blk.any():
            out_blk = torch.where(holes_blk.unsqueeze(1), src_blk, out_blk)

        # 5) 上采样回网格分辨率
        aligned_grid = out_blk.repeat_interleave(Kg, 2).repeat_interleave(Kg, 3)  # [B,C,h,w]
        # 如需原始像素，再 repeat_interleave(s, 2/3)

        return aligned_grid, out_blk, weight, norm_blk

class BackwardBlockAggregator(nn.Module):
    """
    向量化 & 覆盖写回版本
    - 覆盖策略：后续更细粒度块直接覆盖上一层块的 MV
      pred_mv = torch.where(block_mask, mv_block_out, pred_mv)
    - 去掉 Python for 循环的细分逻辑，使用 unfold + gather + fold 完成
    """
    def __init__(self, in_channels=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2)
        )

    @staticmethod
    def _get_coords(H, W, K, device):
        """
        生成块起点坐标网格 (y0, x0) 形状：[1, L]
        K: patch (kernel/stride) size in pixels
        """
        L_h = H // K
        L_w = W // K
        y0 = torch.arange(0, H, K, device=device).view(1, L_h, 1).repeat(1, 1, L_w).reshape(1, -1)
        x0 = torch.arange(0, W, K, device=device).view(1, 1, L_w).repeat(1, L_h, 1).reshape(1, -1)
        return y0, x0, L_h, L_w

    def _predict_block_mv_once(self, features, current_grain_map, block_size,
                               feat_unf_cache, grain_unf_cache):
        """
        单一 block_size 尺度下的 MV 预测（块级+折回整图）+ 有效块 mask
        返回：
            mv_pred      [B, 2, L]       # 块级 MV
            mv_block_out [B, 2, H, W]    # 折回图像的结果
            block_mask   [B, 1, H, W]    # 像素级有效块掩码
            valid_block_mask [B, L]      # 块级有效掩码
            K                          # patch大小
        """
        B, C, H, W = features.shape
        device = features.device
        K = block_size // 4  # 与原代码一致

        # -------- 1) 计算 valid_block_mask --------
        # unfold current_grain_map
        unfolded_grain = F.unfold(current_grain_map.unsqueeze(1).float(),
                                  kernel_size=K, stride=K)               # [B, K*K, L]
        valid_block_mask = (unfolded_grain == block_size).all(dim=1)       # [B, L]

        # -------- 2) unfold features（缓存） --------
        if (K not in feat_unf_cache) or (feat_unf_cache[K] is None):
            feat_unf_cache[K] = F.unfold(features, kernel_size=K, stride=K)  # [B, C*K*K, L]
        feat_unf = feat_unf_cache[K]

        # 池化块特征
        B_, CK, L = feat_unf.shape
        feat_patch  = feat_unf.view(B, C, K, K, L)
        feat_pooled = feat_patch.mean(dim=[2, 3]).permute(0, 2, 1)   # [B, L, C]

        # -------- 3) 仅对有效块跑 MLP --------
        flat_feat  = feat_pooled.reshape(-1, C)         # [B*L, C]
        flat_valid = valid_block_mask.reshape(-1)       # [B*L]
        mv_pred_flat = torch.zeros((B * L, 2), device=device)
        if flat_valid.any():
            mv_pred_flat[flat_valid] = self.mlp(flat_feat[flat_valid])
        mv_pred = mv_pred_flat.view(B, L, 2).permute(0, 2, 1)        # [B, 2, L]

        # -------- 4) fold 回整图 + 归一化 --------
        mv_expanded = mv_pred.repeat_interleave(K * K, dim=1)         # [B, 2*K*K, L]
        mv_block_out = F.fold(mv_expanded, output_size=(H, W),
                              kernel_size=K, stride=K)                # [B, 2, H, W]

        # 归一化（避免理论重叠时的叠加）
        norm = F.fold(valid_block_mask.float().unsqueeze(1)
                      .repeat(1, 2 * K * K, 1),
                      output_size=(H, W), kernel_size=K, stride=K)
        mv_block_out = mv_block_out / (norm + 1e-6)

        # block_mask：像素级有效块
        block_mask = F.fold(valid_block_mask.float().unsqueeze(1).repeat(1, K * K, 1),
                            output_size=(H, W),
                            kernel_size=K, stride=K).clamp(0, 1)      # [B,1,H,W]

        return mv_pred, mv_block_out, block_mask.bool(), valid_block_mask, K

    def _update_grain_map_vectorized(self, grain_map_prev, current_grain_map,
                                     mv_pred, valid_block_mask, block_size,
                                     K, y0, x0, L_h, L_w):
        """
        根据上一帧粒度图 grain_map_prev 判定是否细分，并批量更新 current_grain_map
        mv_pred: [B, 2, L]
        valid_block_mask: [B, L]
        """
        B, H, W = current_grain_map.shape
        device = current_grain_map.device

        # 块级 MV -> 参考块起点 (x_ref, y_ref)
        mv_pred_flat = mv_pred.permute(0, 2, 1)  # [B, L, 2]

        x_ref = (x0 + mv_pred_flat[..., 0]).long().clamp(0, W - K)   # [B, L]
        y_ref = (y0 + mv_pred_flat[..., 1]).long().clamp(0, H - K)   # [B, L]

        # 参考块 index
        L = L_h * L_w
        L_idx = (y_ref // K) * L_w + (x_ref // K)                    # [B, L]

        # unfold grain_map_prev for this K （缓存可选，因 block_size 不同 K 不同）
        gm_prev_unf = F.unfold(grain_map_prev.unsqueeze(1).float(),
                               kernel_size=K, stride=K)              # [B, K*K, L]

        # gather 参考区域
        ref_region = torch.gather(
            gm_prev_unf, 2,
            L_idx.unsqueeze(1).expand(-1, K * K, -1)
        ).permute(0, 2, 1)                                           # [B, L, K*K]

        # 判定是否需要 split
        if block_size == 16:
            should_split = ((ref_region == 8) | (ref_region == 4)).any(dim=-1)
        else:  # block_size == 8
            should_split = (ref_region == 4).any(dim=-1)

        # 必须是当前层有效块才 split
        should_split &= valid_block_mask                              # [B, L]

        if not should_split.any():
            return current_grain_map  # 无需更新

        # 将 should_split 折回像素 mask
        split_unf = should_split.unsqueeze(1).float().repeat(1, K * K, 1)  # [B, K*K, L]
        split_mask = F.fold(split_unf, output_size=(H, W),
                            kernel_size=K, stride=K).bool()                # [B,1,H,W]
        split_mask = split_mask.squeeze(1)                                 # [B,H,W]

        finer_block = block_size // 2
        current_grain_map = torch.where(split_mask, finer_block, current_grain_map)
        return current_grain_map

    def forward(self, features, grain_map_prev, return_debug=False):
        """
        features: [B,C,H,W]
        grain_map_prev: [B,H,W]  上一帧粒度图
        return_debug: 返回中间变量字典（可选）
        """
        B, C, H, W = features.shape
        device = features.device

        # 最终输出 MV
        pred_mv = torch.zeros((B, 2, H, W), device=device)

        # 初始粒度图：全部 16
        current_grain_map = torch.full((B, H, W), 4, device=device)

        # 缓存 unfold(features) 的结果，避免重复计算
        feat_unf_cache = {}
        # 若你想缓存 grain_map_prev 的 unfold，也可以在此定义 dict（但我们在 _update 中调一次即可）

        debug_info = {} if return_debug else None

        # 三级粒度：16 -> 8 -> 4
        for block_size in [16 , 8, 4]:

            mv_pred, mv_block_out, block_mask, valid_block_mask, K = \
                self._predict_block_mv_once(features,
                                            current_grain_map,
                                            block_size,
                                            feat_unf_cache,
                                            grain_unf_cache=None)

            # 覆盖写回（而不是累加）
            # block_mask: [B,1,H,W]  -> 自动广播到 [B,2,H,W]
            pred_mv = torch.where(block_mask, mv_block_out, pred_mv)

            break

            # 还可把 block_mask 也覆盖到当前粒度层已完成的位置，避免下层重复（逻辑上无需）
            if block_size > 4:
                # 预先生成坐标（可缓存/复用）
                y0, x0, L_h, L_w = self._get_coords(H, W, K, device)
                current_grain_map = self._update_grain_map_vectorized(
                    grain_map_prev, current_grain_map,
                    mv_pred, valid_block_mask,
                    block_size, K, y0, x0, L_h, L_w
                )

            if return_debug:
                debug_info[f"layer_{block_size}"] = {
                    "mv_pred": mv_pred.detach(),
                    "block_mask": block_mask.detach(),
                    "valid_block_mask": valid_block_mask.detach(),
                    "current_grain_map": current_grain_map.detach().clone()
                }

        if return_debug:
            return pred_mv, debug_info
        return pred_mv



class BlockMVPredictor(nn.Module):
    def __init__(self, mv_channels=2, base_channels=64):
        super().__init__()
        self.encoder = MVEncoder(in_channels=mv_channels, base_channels=base_channels)
        self.alignment = LocalShiftAligner_Q2P(in_ch=base_channels, radius=2, scale=4)
        self.aggregator = BlockAggregator(in_channels=base_channels)

    def forward(self, mv_history):
        # mv_history: [B, T*2, H, W] (T frames of MV)
        # grain_map: [B, H, W] with {4,8,16}
        feat = self.encoder(mv_history)
        aligned_feat,_,_,norm_blk = self.alignment(feat, mv_history, block_size_pix=4)
        pred_mv = self.aggregator(aligned_feat)
        return pred_mv  # [B, 2, H, W]
