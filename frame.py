# yuv420_io.py
# -*- coding: utf-8 -*-
from typing import Optional, Tuple
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _meshgrid_hw(h: int, w: int, device, dtype):
    try:
        return torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype),
            torch.arange(w, device=device, dtype=dtype),
            indexing="ij",
        )
    except TypeError:
        return torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype),
            torch.arange(w, device=device, dtype=dtype),
        )


def _normalize_grid(x: torch.Tensor, y: torch.Tensor, h: int, w: int) -> torch.Tensor:
    grid_x = (x / (w - 1)) * 2 - 1
    grid_y = (y / (h - 1)) * 2 - 1
    return torch.stack([grid_x, grid_y], dim=-1)


def _ensure_parent_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

@torch.no_grad()
def warp_prev_frame_yuv420_with_block_mv_nobatch(
    prev_y: torch.Tensor,             # [H, W], 值域建议[0,1]
    prev_u: torch.Tensor,             # [H//2, W//2]
    prev_v: torch.Tensor,             # [H//2, W//2]
    mv_pixel_block: torch.Tensor,     # [2, H4, W4], 单位=亮度像素(luma px)，目标网格=t帧
    holes_mask_block: Optional[torch.Tensor] = None,  # [H4, W4], 1=空洞，可选
    block_size: int = 4,              # 亮度平面的块边长
    padding_mode: str = "border",     # 'zeros' | 'border' | 'reflection'
    clamp01: bool = True,
    chroma_siting: str = "centered",  # 'cosited' | 'centered'
    bilinear: bool = True,            # True='bilinear'，False='nearest'
):
    """
    在 YUV420 平面上执行基于块级MV的反向采样（从 t-1 取到 t），无 batch 维。
      - 输入：
          prev_y: [H,W]
          prev_u: [H/2,W/2]
          prev_v: [H/2,W/2]
          mv_pixel_block: [2,H4,W4]（dx,dy），单位=亮度像素，定义为“从上一帧到当前帧”的位移
          holes_mask_block: [H4,W4]，1=空洞（按块）
      - 返回：
          (y_warp,u_warp,v_warp): [H,W], [H/2,W/2], [H/2,W/2]
          (valid_y,valid_u,valid_v): 对应界内掩膜，float，形状同各自平面
          (holes_y,holes_u,holes_v): 若提供 holes，则为像素级空洞掩膜；否则均为 None
    """
    assert prev_y.ndim == 2, "prev_y 应为 [H,W]"
    assert prev_u.ndim == 2 and prev_v.ndim == 2, "prev_u/prev_v 应为 [H/2,W/2]"
    assert mv_pixel_block.ndim == 3 and mv_pixel_block.size(0) == 2, "mv 应为 [2,H4,W4]"

    device = prev_y.device
    dtype  = prev_y.dtype

    H, W   = prev_y.shape
    Hc, Wc = prev_u.shape[-2], prev_u.shape[-1]
    assert Hc * 2 == H and Wc * 2 == W, "U/V 应为 H/2 × W/2"

    # --- 亮度：块级 MV 上采样到像素级 [2,H,W] ---
    mv_px_y = F.interpolate(mv_pixel_block.unsqueeze(0), scale_factor=block_size, mode="nearest").squeeze(0)  # [2,H,W]
    dx_y, dy_y = mv_px_y[0], mv_px_y[1]  # [H,W]

    # 网格（兼容旧版 torch：不带 indexing 参数）
    yy, xx = _meshgrid_hw(H, W, device, dtype)

    # 反向取样：src = dest + mv （若你的 mv 定义为 t-1->t，则此处保持 +dx/+dy）
    src_x_y = xx + dx_y
    src_y_y = yy + dy_y

    # 越界掩膜（亮度）
    valid_y = (src_x_y >= 0) & (src_x_y <= (W-1)) & (src_y_y >= 0) & (src_y_y <= (H-1))
    valid_y = valid_y.to(prev_y.dtype)  # [H,W]

    # 归一化到 [-1,1]（align_corners=True）
    grid_yplane = _normalize_grid(src_x_y, src_y_y, H, W)

    # 亮度采样（补 N,C 维）
    mode = "bilinear" if bilinear else "nearest"
    y_warp = F.grid_sample(
        prev_y.unsqueeze(0).unsqueeze(0),            # [1,1,H,W]
        grid_yplane.unsqueeze(0),                    # [1,H,W,2]
        mode=mode, padding_mode=padding_mode, align_corners=True
    ).squeeze(0).squeeze(0)                          # [H,W]

    # --- 色度（420）：把亮度 src 坐标映射到色度坐标，再考虑 siting 偏移 ---
    if chroma_siting.lower() == "cosited":
        off = 0.0
    else:
        off = 0.5  # 常见 centered 采样（H.264/H.265）

    src_x_c = src_x_y * 0.5 - off
    src_y_c = src_y_y * 0.5 - off

    valid_c = (src_x_c >= 0) & (src_x_c <= (Wc-1)) & (src_y_c >= 0) & (src_y_c <= (Hc-1))
    valid_u = valid_c.to(prev_u.dtype)  # [H,W]（先按亮度大小，稍后降采到色度分辨率）
    valid_v = valid_u.clone()

    # 归一化到色度尺寸
    grid_cplane = _normalize_grid(src_x_c, src_y_c, Hc, Wc)

    # 为避免直接用 H×W 网格去采 Hc×Wc 图像：把网格降采到色度分辨率
    grid_u = F.interpolate(grid_cplane.permute(2,0,1).unsqueeze(0), size=(Hc,Wc), mode="area").squeeze(0).permute(1,2,0)  # [Hc,Wc,2]
    grid_v = grid_u

    u_warp = F.grid_sample(
        prev_u.unsqueeze(0).unsqueeze(0),            # [1,1,Hc,Wc]
        grid_u.unsqueeze(0),                         # [1,Hc,Wc,2]
        mode=mode, padding_mode=padding_mode, align_corners=True
    ).squeeze(0).squeeze(0)                          # [Hc,Wc]

    v_warp = F.grid_sample(
        prev_v.unsqueeze(0).unsqueeze(0),
        grid_v.unsqueeze(0),
        mode=mode, padding_mode=padding_mode, align_corners=True
    ).squeeze(0).squeeze(0)                          # [Hc,Wc]

    # 同步把 valid 掩膜降采到色度分辨率（取邻域平均后阈值，或直接 area）
    valid_u = F.interpolate(valid_u.unsqueeze(0).unsqueeze(0), size=(Hc,Wc), mode="area").squeeze(0).squeeze(0)
    valid_v = valid_u.clone()

    # --- 空洞处理（可选） ---
    holes_y = holes_u = holes_v = None
    if holes_mask_block is not None:
        # 亮度：块级空洞 -> 像素级
        holes_y = F.interpolate(holes_mask_block.float().unsqueeze(0).unsqueeze(0),
                                scale_factor=block_size, mode="nearest").squeeze(0).squeeze(0)  # [H,W]
        y_warp = y_warp * (1.0 - holes_y)

        # 色度：块边在色度为 block_size//2
        bs_c = max(1, block_size // 2)
        holes_uv = F.interpolate(holes_mask_block.float().unsqueeze(0).unsqueeze(0),
                                 scale_factor=bs_c, mode="nearest").squeeze(0).squeeze(0)     # [Hc,Wc]
        holes_u = holes_uv
        holes_v = holes_uv
        u_warp = u_warp * (1.0 - holes_uv)
        v_warp = v_warp * (1.0 - holes_uv)

    # 可选：再乘 valid（grid_sample 已做边界处理）
    # y_warp = y_warp * valid_y
    # u_warp = u_warp * valid_u
    # v_warp = v_warp * valid_v

    if clamp01:
        y_warp = y_warp.clamp(0.0, 1.0)
        u_warp = u_warp.clamp(0.0, 1.0)
        v_warp = v_warp.clamp(0.0, 1.0)

    return (y_warp, u_warp, v_warp), (valid_y, valid_u, valid_v), (holes_y, holes_u, holes_v)


@torch.no_grad()
def warp_prev_frame_with_block_mv(
    prev_frame: torch.Tensor,          # [B,3,H,W], 取值建议 [0,1]
    mv_pixel_block: torch.Tensor,      # [B,2,H4,W4], 预测的块级 MV (像素单位，dx,dy；目标网格= t 帧)
    holes_mask_block: torch.Tensor = None,  # [B,1,H4,W4], 1=空洞（无块落入该目标格）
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
    yy, xx = _meshgrid_hw(H, W, device, dtype)
    # 反向取样：src = dest - mv
    src_x = xx.unsqueeze(0) + dx
    src_y = yy.unsqueeze(0) + dy

    # 边界合法性（可用于调试/加权）
    valid = (src_x >= 0) & (src_x <= (W - 1)) & (src_y >= 0) & (src_y <= (H - 1))
    valid_mask = valid.unsqueeze(1)  # [B,1,H,W]

    # 归一化到 [-1,1]（align_corners=True）
    grid = _normalize_grid(src_x, src_y, H, W)  # [B,H,W,2]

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
    coarse_t = coarse_t#*valid_mask + (~valid_mask)*prev_frame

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

    Y = torch.from_numpy(y.reshape(h, w)).float()/255
    U = torch.from_numpy(u.reshape(h//2, w//2)).float()/255
    V = torch.from_numpy(v.reshape(h//2, w//2)).float()/255
    if device is not None:
        Y = Y.to(device); U = U.to(device); V = V.to(device)
    return Y, U, V
    #return yuv420_to_rgb_torch(Y, U, V, color_range=color_range, standard=standard, upsample=upsample)


def yuv420_to_rgb(
    y: torch.Tensor,   # [B,1,H,W], 值建议在[0,1]
    u: torch.Tensor,   # [B,1,H/2,W/2], 值建议在[0,1]
    v: torch.Tensor,   # [B,1,H/2,W/2], 值建议在[0,1]
    standard: str = "bt601",  # 目前支持 bt601
    full_range: bool = True   # True=全范围(0..1映射到0..255)；False=video range/studio range
) -> np.ndarray:
    """
    返回: RGB 图像数组 [B,H,W,3]，范围已裁剪到 [0,1]（float32）
    """
    assert y.ndim == 4 and u.ndim == 4 and v.ndim == 4
    B, _, H, W = y.shape
    Hc, Wc = u.shape[-2], u.shape[-1]
    assert Hc*2 == H and Wc*2 == W, "U/V 尺寸应为 Y 的一半（4:2:0）"
    device = y.device
    dtype  = y.dtype

    # 将 U/V 上采样到亮度尺寸
    u_up = F.interpolate(u, size=(H, W), mode="bilinear", align_corners=True)
    v_up = F.interpolate(v, size=(H, W), mode="bilinear", align_corners=True)

    # 转到 numpy 做矩阵更直观（也可以保持 torch 计算）
    Y = y.squeeze(1).detach().cpu().numpy().astype(np.float32)   # [B,H,W]
    U = u_up.squeeze(1).detach().cpu().numpy().astype(np.float32)
    V = v_up.squeeze(1).detach().cpu().numpy().astype(np.float32)

    if standard.lower() != "bt601":
        raise NotImplementedError("当前示例实现了 BT.601，如需 BT.709/2020 可扩展矩阵。")

    if full_range:
        # BT.601 Full Range
        # 假设输入已经是 [0,1]，U/V 的 0.5 是中性点
        Uc = U - 0.5
        Vc = V - 0.5
        R = Y + 1.4020 * Vc
        G = Y - 0.344136 * Uc - 0.714136 * Vc
        B = Y + 1.7720 * Uc
    else:
        # BT.601 Studio/Video Range
        # Y ∈ [16/255, 235/255], U/V ∈ [16/255, 240/255]
        # 常见系数：
        # C = Y - 16/255 ; D = U - 0.5 ; E = V - 0.5
        # R = 1.164383*C + 1.596027*E
        # G = 1.164383*C - 0.391762*D - 0.812968*E
        # B = 1.164383*C + 2.017232*D
        C = Y - (16.0/255.0)
        D = U - 0.5
        E = V - 0.5
        R = 1.164383 * C + 1.596027 * E
        G = 1.164383 * C - 0.391762 * D - 0.812968 * E
        B = 1.164383 * C + 2.017232 * D

    rgb = np.stack([R, G, B], axis=-1)  # [B,H,W,3]
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb

def save_rgb_batch_as_png(
    rgb: np.ndarray,           # [B,H,W,3], float in [0,1]
    out_path: str,             # 保存路径；B>1时会自动加索引
    make_dirs: bool = True
):
    if make_dirs:
        _ensure_parent_dir(out_path)
    B = rgb.shape[0]
    paths = []
    if B == 1:
        img = (rgb[0] * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(img).save(out_path)
        paths.append(out_path)
    else:
        stem, ext = os.path.splitext(out_path)
        if ext == "":
            ext = ".png"
        for i in range(B):
            p = f"{stem}_{i:02d}{ext}"
            img = (rgb[i] * 255.0 + 0.5).astype(np.uint8)
            Image.fromarray(img).save(p)
            paths.append(p)
    return paths

# --------- 从 warp 函数 tuple 结果提取并保存 ---------
def save_warped_yuv420_tuple_to_png(
    warp_output_tuple,
    out_path: str,
    standard: str = "bt601",
    full_range: bool = True
):
    """
    warp_output_tuple 形如：
      (
        (y_warp, u_warp, v_warp),              # 每个分别为 [B,1,H,W] 或 [B,1,H/2,W/2]
        (valid_y, valid_u, valid_v),           # 可选
        (holes_y, holes_u, holes_v)            # 可选
      )
    只需传入第一个元素也可以：((y,u,v), _, _)
    """
    # 允许传进来仅仅是 (y,u,v)
    if isinstance(warp_output_tuple, (list, tuple)) and len(warp_output_tuple) > 0:
        first = warp_output_tuple[0]
        if isinstance(first, (list, tuple)) and len(first) == 3:
            y_warp, u_warp, v_warp = first
        else:
            # 直接就是 (y,u,v)
            y_warp, u_warp, v_warp = warp_output_tuple
    else:
        raise ValueError("warp_output_tuple 结构不正确，应包含 (y,u,v)。")

    # 防御性检查
    for t in (y_warp, u_warp, v_warp):
        assert isinstance(t, torch.Tensor) and t.ndim == 4 and t.size(1) == 1, "期望 [B,1,H,W] 或 [B,1,H/2,W/2] 的 tensor"

    # 转换成 RGB
    rgb = yuv420_to_rgb(y_warp, u_warp, v_warp, standard=standard, full_range=full_range)

    # 保存
    return save_rgb_batch_as_png(rgb, out_path)
