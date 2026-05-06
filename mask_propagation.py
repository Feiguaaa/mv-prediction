# Test script: new_mask = prev_mask OR backward-warp(prev_mask, mv_bwd)
# Assumes mask and mv are the same spatial size HxW.
import os
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.utils import save_image

_grid_cache = {}  # (H,W,device,dtype) -> (xx,yy)


def _to_tensor(x, *, device=None, dtype=torch.float32) -> torch.Tensor:
    if torch.is_tensor(x):
        t = x
    else:
        t = torch.from_numpy(x)
    if device is not None:
        t = t.to(device)
    return t.to(dtype=dtype)

def _get_base_grid(H, W, device, dtype):
    key = (H, W, device, dtype)
    if key in _grid_cache:
        return _grid_cache[key]
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij"
    )
    _grid_cache[key] = (xx, yy)
    return xx, yy


def _normalize_grid(x_ref: torch.Tensor, y_ref: torch.Tensor, H: int, W: int, align_corners: bool) -> torch.Tensor:
    if align_corners:
        x_norm = x_ref * (2.0 / (W - 1)) - 1.0
        y_norm = y_ref * (2.0 / (H - 1)) - 1.0
    else:
        x_norm = (x_ref + 0.5) * (2.0 / W) - 1.0
        y_norm = (y_ref + 0.5) * (2.0 / H) - 1.0
    return torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0)


def _upsample_mv(mv_bwd: torch.Tensor, H: int, W: int) -> torch.Tensor:
    if mv_bwd.shape[0] == H and mv_bwd.shape[1] == W:
        return mv_bwd
    mv = mv_bwd.permute(2, 0, 1).unsqueeze(0)
    mv = F.interpolate(mv, size=(H, W), mode="nearest")
    return mv.squeeze(0).permute(1, 2, 0)


def _warp_mask(
    prev_mask,
    mv_bwd,
    *,
    mode: str,
    align_corners: bool,
) -> torch.Tensor:
    prev_mask = _to_tensor(prev_mask)
    mv_bwd = _to_tensor(mv_bwd)
    device = prev_mask.device
    dtype = torch.float32

    prev_mask = prev_mask.to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
    H, W = prev_mask.shape[-2:]
    mv_bwd = mv_bwd.to(device=device, dtype=dtype)
    mv_bwd = _upsample_mv(mv_bwd, H, W)

    dx = mv_bwd[..., 0]
    dy = mv_bwd[..., 1]
    xx, yy = _get_base_grid(H, W, device, dtype)

    x_ref = (xx + dx).clamp(0, W - 1)
    y_ref = (yy + dy).clamp(0, H - 1)
    grid = _normalize_grid(x_ref, y_ref, H, W, align_corners)

    warped = F.grid_sample(
        prev_mask,
        grid,
        mode=mode,
        padding_mode="zeros",
        align_corners=align_corners,
    )
    return warped[0, 0]

def backward_warp_mask_fast(prev_mask, mv_bwd, *, scale=4, mode="nearest", align_corners=True):
    """
    prev_mask: [H,W]  (numpy 或 tensor)
    mv_bwd   : [h,w,2] 或 [H,W,2]  (dx,dy)
    scale   : 如果 mv 是低分辨率，位移缩放因子（例如 4）
    mode    : 'nearest'（mask推荐）或 'bilinear'
    """
    return _warp_mask(prev_mask, mv_bwd, mode=mode, align_corners=align_corners)


def backward_warp_mask(prev_mask, mv_bwd):
    """
    prev_mask : [H,W] (0/1 float)
    mv_bwd    : [H,W,2] (dx,dy 像素位移)
    Returns   : warped_mask : [H,W]
    """
    warped = _warp_mask(prev_mask, mv_bwd, mode="bilinear", align_corners=True)
    return warped.cpu().numpy()

def show_img(img, title):
    arr = img[0,0].detach().cpu().numpy()
    plt.figure()
    plt.imshow(arr, vmin=0, vmax=1)
    plt.title(title)
    plt.axis('off')
    plt.show()


# yuv420_io.py
# -*- coding: utf-8 -*-

def save_coarse_batch_torchvision(coarse_t: torch.Tensor, out_dir: str, prefix: str = "coarse"):
    """
    coarse_t: [B,3,H,W] float, 推荐范围 [0,1]
    """
    os.makedirs(out_dir, exist_ok=True)
    x = coarse_t.detach().clamp(0, 1).cpu()  # 从GPU取回，裁剪到 [0,1]
    B = x.size(0)
    for i in range(B):
        path = os.path.join(out_dir, f"{prefix}_{i:05d}.png")
        save_image(x[i], path)  # 直接保存，保持 sRGB


@torch.no_grad()
def warp_prev_frame_with_block_mv(
    prev_frame: torch.Tensor,          # [B,3,H,W], 取值建议 [0,1]
    mv_pixel_block: torch.Tensor,      # [B,2,H4,W4], 预测的块级 MV (像素单位，dx,dy；目标网格= t 帧)
    holes_mask_block: Optional[torch.Tensor] = None,  # [B,1,H4,W4], 1=空洞（无块落入该目标格）
    block_size: int = 4,
    padding_mode: str = "border",      # 'zeros' | 'border' | 'reflection'
    clamp01: bool = True,
):
    """
    将上一帧 prev_frame 用块级像素 MV warp 成粗略修复帧 coarse_t。

    坐标与方向约定（与前面模块一致）：
      - mv_pixel_block 给的是“从上一帧(t-1)到当前帧(t)的块位移”，落在“目标网格”（t 帧）上。
      - 反向采样：当前像素 p_t = (x,y) 从上一帧取 p_{t-1} = p_t - mv(p_t)。
      - dx>0 表示向右移动，dy>0 表示向下移动（图像坐标）。

    返回:
      coarse_t:     [B,3,H,W]  warp 结果；若提供 holes_mask_block，会在空洞处置 0
      valid_mask:   [B,1,H,W]  采样坐标落在边界内的掩膜（True=在界内）
      holes_pxmask: [B,1,H,W]  像素级空洞掩膜（若未提供 holes 则返回 None）
    """
    assert prev_frame.dim() == 4 and prev_frame.size(1) == 3, "prev_frame=[B,3,H,W]"
    assert mv_pixel_block.dim() == 4 and mv_pixel_block.size(1) == 2, "mv_pixel_block=[B,2,H4,W4]"
    B, _, H, W = prev_frame.shape
    _, _, H4, W4 = mv_pixel_block.shape
    assert H == H4 * block_size and W == W4 * block_size, \
        f"H/W 与块网格不匹配: got H={H},W={W}, but H4*{block_size}={H4*block_size}, W4*{block_size}={W4*block_size}"

    device = prev_frame.device
    dtype  = prev_frame.dtype

    # 1) 把块级 MV 放大到像素级（每个 4×4 块相同 -> 最近邻）
    mv_px = F.interpolate(mv_pixel_block, scale_factor=block_size, mode="nearest")  # [B,2,H,W]
    dx = mv_px[:, 0]  # [B,H,W]
    dy = mv_px[:, 1]

    # 2) 构建采样网格（align_corners=True，对应归一化 formula：coord_norm = 2*x/(W-1)-1）
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij"
    )
    # 反向取样：src = dest - mv
    src_x = xx.unsqueeze(0) + dx
    src_y = yy.unsqueeze(0) + dy

    # 边界合法性（可用于调试/加权）
    valid = (src_x >= 0) & (src_x <= (W - 1)) & (src_y >= 0) & (src_y <= (H - 1))
    valid_mask = valid.unsqueeze(1)  # [B,1,H,W]

    # 归一化到 [-1,1]（align_corners=True）
    grid_x = (src_x / (W - 1)) * 2 - 1
    grid_y = (src_y / (H - 1)) * 2 - 1
    grid = torch.stack([grid_x, grid_y], dim=-1)  # [B,H,W,2]

    # 3) grid_sample 拉取上一帧
    coarse_t = F.grid_sample(
        prev_frame, grid, mode="bilinear",
        padding_mode=padding_mode, align_corners=True
    )

    # 4) 可选：将块级 holes mask 放大到像素级，并把空洞处清零（强调“无初值”）
    holes_pxmask = None
    if holes_mask_block is not None:
        assert holes_mask_block.shape[:2] == (B, 1)
        holes_pxmask = F.interpolate(holes_mask_block.float(), scale_factor=block_size, mode="nearest")
        coarse_t = coarse_t * (1.0 - holes_pxmask)

    # 5) 越界位置清零（grid_sample 已按 padding_mode 处理；这里再用 valid 保守裁掉）
    coarse_t = coarse_t * valid_mask

    if clamp01:
        coarse_t = coarse_t.clamp(0.0, 1.0)

    return coarse_t, valid_mask, holes_pxmask


# ---------- 尺寸与计数 ----------
def yuv420_frame_size(w: int, h: int) -> int:
    """每帧字节数：Y(HW) + U(HW/4) + V(HW/4) = 1.5*HW"""
    return (w * h * 3) // 2

# ---------- YUV420p → RGB ----------
def yuv420_to_rgb_torch(
    Y: torch.Tensor, U: torch.Tensor, V: torch.Tensor,
    color_range: str = "tv",      # "tv"=有限(16..235/240)，"full"=全(0..255)
    standard: str = "bt601",      # "bt601" | "bt709"
    upsample: str = "bilinear"    # "bilinear" | "nearest"
) -> torch.Tensor:
    """
    输入:
      Y: [H,W]；U: [H/2,W/2]；V: [H/2,W/2]，float（0..255）
    输出:
      RGB: [3,H,W]，float，范围约 0..1（已 clamp）
    """
    assert Y.dim()==2 and U.shape[0]*2==Y.shape[0] and U.shape[1]*2==Y.shape[1]
    device = Y.device
    dtype  = Y.dtype
    H, W = Y.shape

    # 上采样 U,V → [1,1,H,W]
    U_up = F.interpolate(U.view(1,1,H//2,W//2), scale_factor=2, mode=upsample, align_corners=False)
    V_up = F.interpolate(V.view(1,1,H//2,W//2), scale_factor=2, mode=upsample, align_corners=False)
    Y = Y.view(1,1,H,W)

    if color_range.lower() == "tv":      # 有限范围
        C = (Y - 16.0).clamp(min=0.0)
        D = U_up - 128.0
        E = V_up - 128.0
        if standard.lower() == "bt709":
            # BT.709 limited
            R = 1.164384 * C + 1.792741 * E
            G = 1.164384 * C - 0.213249 * D - 0.532909 * E
            B = 1.164384 * C + 2.112402 * D
        else:
            # BT.601 limited
            R = 1.164383 * C + 1.596027 * E
            G = 1.164383 * C - 0.391762 * D - 0.812968 * E
            B = 1.164383 * C + 2.017232 * D
    else:                                 # 全范围
        Yf = Y
        D = U_up - 128.0
        E = V_up - 128.0
        if standard.lower() == "bt709":
            # 常用 JPEG full-range 依然沿用 601 系数也常见；这里给出 601 full 的经典式
            R = Yf + 1.5748 * E
            G = Yf - 0.1873 * D - 0.4681 * E
            B = Yf + 1.8556 * D
        else:
            # BT.601 full
            R = Yf + 1.4020 * E
            G = Yf - 0.344136 * D - 0.714136 * E
            B = Yf + 1.7720 * D

    # 拼接与缩放到 0..1
    rgb = torch.cat([R, G, B], dim=1) / 255.0
    rgb = rgb.clamp(0.0, 1.0).squeeze(0)  # [3,H,W]
    return rgb.to(dtype)


# ---------- 读取单帧 ----------
def read_yuv420_frame(
    path: str, w: int, h: int, idx: int,
    device: Optional[torch.device] = None,
    color_range: str = "tv",
    standard: str = "bt601",
    upsample: str = "bilinear"
) -> torch.Tensor:
    """
    读取第 idx 帧（0-based）为 RGB [3,H,W]，范围 0..1
    """
    fs = yuv420_frame_size(w, h)
    off = idx * fs
    with open(path, "rb") as f:
        #f.seek(off, os.SEEK_SET)
        
        y = np.fromfile(f, count=w*h, dtype=np.uint8)
        u = np.fromfile(f, count=(w//2)*(h//2), dtype=np.uint8)
        v = np.fromfile(f, count=(w//2)*(h//2), dtype=np.uint8)

    if y.size != w*h or u.size != (w//2)*(h//2) or v.size != (w//2)*(h//2):
        raise EOFError(f"请求的帧 {idx} 超出文件范围")

    Y = torch.from_numpy(y.reshape(h, w)).float()
    U = torch.from_numpy(u.reshape(h//2, w//2)).float()
    V = torch.from_numpy(v.reshape(h//2, w//2)).float()
    if device is not None:
        Y = Y.to(device); U = U.to(device); V = V.to(device)

    return yuv420_to_rgb_torch(Y, U, V, color_range=color_range, standard=standard, upsample=upsample)


# ---------- 使用 memmap 的批量/滑窗读取（高效） ----------
class YUV420Memmap:
    """
    更快的随机访问：一次 mmap 整个文件，get(i) 常数时间切片。
    """
    def __init__(self, path: str, w: int, h: int):
        self.path = path
        self.w, self.h = w, h
        self.frame_bytes = yuv420_frame_size(w, h)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        if self.mm.size % self.frame_bytes != 0:
            raise ValueError("文件大小与分辨率不匹配（不是整数帧数）")
        self.n = self.mm.size // self.frame_bytes

    def __len__(self): return self.n

    def get_planes(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        w, h, fs = self.w, self.h, self.frame_bytes
        off = idx * fs
        y_sz = w*h
        u_sz = (w//2)*(h//2)
        v_sz = u_sz
        y = self.mm[off : off + y_sz].reshape(h, w)
        u = self.mm[off + y_sz : off + y_sz + u_sz].reshape(h//2, w//2)
        v = self.mm[off + y_sz + u_sz : off + y_sz + u_sz + v_sz].reshape(h//2, w//2)
        return y, u, v

    def get_rgb(
        self, idx: int, device: Optional[torch.device] = None,
        color_range: str = "tv", standard: str = "bt601", upsample: str = "bilinear"
    ) -> torch.Tensor:
        y,u,v = self.get_planes(idx)
        Y = torch.from_numpy(y).float()
        U = torch.from_numpy(u).float()
        V = torch.from_numpy(v).float()
        if device is not None:
            Y = Y.to(device); U = U.to(device); V = V.to(device)
        return yuv420_to_rgb_torch(Y, U, V, color_range=color_range, standard=standard, upsample=upsample)


def read_hist3_stack(
    yuv: YUV420Memmap, t: int, device: Optional[torch.device] = None,
    color_range: str = "tv", standard: str = "bt601", upsample: str = "bilinear"
) -> torch.Tensor:
    """
    返回 [9,H,W]，分别为 t-3, t-2, t-1 的 RGB 拼接。
    """
    assert t >= 3, "t 必须 ≥ 3"
    frames = [yuv.get_rgb(i, device, color_range, standard, upsample) for i in (t-3, t-2, t-1)]
    return torch.cat(frames, dim=0)  # [9,H,W]


# ---------- 简单示例 ----------
'''
if __name__ == "__main__":
    # ---- Synthetic test case ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, H, W = 1, 576//16, 704//16
    prev_mask = torch.zeros(B,1,H,W, device=device)

    # draw some shapes
    prev_mask[:, :, 30:80, 40:120] = 1.0
    prev_mask[:, :, 110:170, 150:230] = 1.0
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device))
    circle = ((yy-140)**2 + (xx-70)**2) <= 18**2
    prev_mask[0,0,circle] = 1.0

    # mv field (same size as mask), pixels, backward (current -> previous)
    mv_bwd = torch.zeros(B,2,H,W, device=device)
    mv_bwd[:,0] = -6.0   # left 6 px
    mv_bwd[:,1] = -4.0   # up   4 px
    # add a smooth column-dependent horizontal variation
    mv_bwd[:,0] += torch.linspace(-3,3,W, device=device)[None,None,None,:].expand(B,1,H,W).squeeze(1)

    # ---- Compute warped + new mask ----
    warped_mask = backward_warp_mask(prev_mask, mv_bwd)
    print(prev_mask.shape, mv_bwd.shape, warped_mask.shape)

    # Binary union: "原先的mask + backward warping后的 mask"
    new_mask = ((prev_mask > 0.5) | (warped_mask > 0.5)).float()

    # ---- Show results ----
    show_img(prev_mask,   "Prev mask (t-1)")
    show_img(warped_mask, "Backward-warped mask via mv_bwd")
    show_img(new_mask,    "New mask = prev OR warped")
'''
