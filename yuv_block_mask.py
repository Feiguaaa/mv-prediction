#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _require_block_divisible(h: int, w: int, bs: int) -> None:
    if h % bs != 0 or w % bs != 0:
        raise ValueError(f"shape ({h}, {w}) not divisible by block size {bs}")


def _reshape_blocks(arr: np.ndarray, bs: int) -> np.ndarray:
    h, w = arr.shape
    _require_block_divisible(h, w, bs)
    return arr.reshape(h // bs, bs, w // bs, bs)
def read_yuv420_frame(path: str, W: int, H: int, frame_idx: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a single frame (Y,U,V) from planar YUV420p file."""
    frame_size = W * H * 3 // 2
    off = frame_idx * frame_size
    with open(path, 'rb') as f:
        f.seek(off)
        y = np.frombuffer(f.read(W * H), dtype=np.uint8)
        u = np.frombuffer(f.read(W * H // 4), dtype=np.uint8)
        v = np.frombuffer(f.read(W * H // 4), dtype=np.uint8)
    if y.size != W*H or u.size != W*H//4 or v.size != W*H//4:
        raise ValueError("文件长度不足：请检查宽高/帧号是否正确")
    Y = y.reshape(H, W)
    U = u.reshape(H//2, W//2)
    V = v.reshape(H//2, W//2)
    return Y, U, V

def block_reduce_sum_abs(diff: np.ndarray, bs: int = 16) -> np.ndarray:
    """Block mean of abs differences -> (H/bs, W/bs)."""
    blocks = _reshape_blocks(np.abs(diff), bs)
    return blocks.mean(axis=(1, 3)).astype(np.float64)
def block_reduce_sum_abs_torch(diff: torch.Tensor, bs: int = 16) -> torch.Tensor:
    """
    diff: [H,W] torch.Tensor
    输出: [H//bs, W//bs] torch.Tensor
    """
    H, W = diff.shape
    _require_block_divisible(H, W, bs)
    # [1,1,H,W]
    diff = diff.abs().unsqueeze(0).unsqueeze(0).float()
    # 用 avg_pool2d 实现 block mean（如果要 sum 用 sum_pool = avg*bs*bs）
    pooled = F.avg_pool2d(diff, kernel_size=bs, stride=bs)
    return pooled.squeeze() #.cpu().numpy()  # 如果最后需要 numpy

def block_reduce_mse(diff: np.ndarray, bs: int = 16) -> np.ndarray:
    """MSE per bs×bs block."""
    blocks = _reshape_blocks(diff.astype(np.float32) ** 2, bs)
    return blocks.mean(axis=(1, 3)).astype(np.float64)

def otsu_thresh(vals: np.ndarray) -> float:
    """Otsu threshold on a 1D array (float64)."""
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmin == vmax:
        return vmax + 1  # all zeros mask
    # 直方图
    hist, edges = np.histogram(vals, bins=256, range=(vmin, vmax))
    prob = hist / hist.sum()
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * (edges[:-1] + edges[1:]) / 2.0)
    mu_t = mu[-1]
    sigma_b2 = (mu_t*omega - mu)**2 / (omega * (1 - omega) + 1e-12)
    k = np.nanargmax(sigma_b2)
    # 阈值取该 bin 的上边界
    return edges[k+1]

def build_mask(
    metric: np.ndarray,
    abs_th: Optional[float] = None,
    topk: Optional[float] = None,
    use_otsu: bool = False,
) -> Tuple[np.ndarray, float]:
    """metric: (H/bs, W/bs) -> binary mask of same size."""
    flat = metric.ravel()
    if abs_th is not None:
        th = float(abs_th)
    elif topk is not None:
        p = min(max(float(topk), 0.0), 100.0)
        th = np.percentile(flat, 100.0 - p)
    elif use_otsu:
        th = otsu_thresh(flat.astype(np.float64))
    else:
        th = np.percentile(flat, 90.0)
    mask = (metric >= th).astype(np.uint8)
    return mask, th

def block_majority_downsample(mask: np.ndarray, bs: int = 16, mode: str = "pad") -> np.ndarray:
    """
    将原分辨率二值 mask（H, W）按块大小 bs×bs 做“多数投票”下采样：
    - 每块里 1 的数量 *严格大于* 一半时，该块置 1，否则置 0。
    - 返回形状为 (H//bs, W//bs) 的块级 mask（若非整除，按 mode 处理边缘）。

    参数
    ----
    mask : np.ndarray
        输入二值数组，dtype 可为 bool/uint8/其它整型，非零视为 1。
    bs : int
        block size（默认 16）。
    mode : {"crop", "pad"}
        - "crop": 直接裁掉无法整除的边缘。
        - "pad": 右/下零填充到 bs 的整数倍再计算。

    返回
    ----
    block_mask : np.ndarray
        (H//bs, W//bs) 的 uint8 数组。
    """
    mask01 = (mask != 0).astype(np.uint8)
    H, W = mask01.shape

    if mode == "pad":
        pad_h = (-H) % bs
        pad_w = (-W) % bs
        if pad_h or pad_w:
            mask01 = np.pad(mask01, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        H, W = mask01.shape
    else:  # crop
        H_aligned = (H // bs) * bs
        W_aligned = (W // bs) * bs
        mask01 = mask01[:H_aligned, :W_aligned]
        H, W = mask01.shape

    # 现在 H、W 都是 bs 的整数倍
    h_blocks = H // bs
    w_blocks = W // bs

    # 重排成 (h_blocks, bs, w_blocks, bs) -> (h_blocks, w_blocks, bs, bs)
    blk = mask01.reshape(h_blocks, bs, w_blocks, bs).swapaxes(1, 2)

    # 统计每个块的 1 的数量
    counts = blk.sum(axis=(2, 3))  # 形状 (h_blocks, w_blocks)

    # “大于一半” -> 2*count > bs*bs  （避免浮点数比较）
    N = bs * bs
    block_mask = ((2 * counts) > N).astype(np.uint8)
    return block_mask


def block_mask_upsample(
    block_mask: np.ndarray,
    bs: int = 16,
    out_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    将块级 mask 还原到像素级（按块重复）。
    若给出 out_shape=(H, W)，会在重复后裁剪到该尺寸（方便和原图对齐）。
    """
    full = np.repeat(np.repeat(block_mask, bs, axis=0), bs, axis=1).astype(np.uint8)
    if out_shape is not None:
        H, W = out_shape
        full = full[:H, :W]
    return full


def save_mask_blk_bin(mask_blk: np.ndarray, prefix="mask_out"):
    """
    保存为自定义BIN：小端 32bit 高度、32bit 宽度，随后紧跟 h*w 个字节(0/1)。
    文件：{prefix}_mask_blk.bin
    """
    h, w = map(int, mask_blk.shape)
    with open(f"{prefix}_mask_blk.bin", "wb") as f:
        f.write(h.to_bytes(4, "little"))
        f.write(w.to_bytes(4, "little"))
        f.write(mask_blk.astype(np.uint8).tobytes(order="C"))
