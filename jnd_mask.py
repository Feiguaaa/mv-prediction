import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import os


_SOBEL_KERNELS = {}


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _patch_mean_numpy(arr: np.ndarray, patch_size: int) -> np.ndarray:
    if arr is None:
        return None
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)

    h, w = arr.shape
    h_fit = (h // patch_size) * patch_size
    w_fit = (w // patch_size) * patch_size
    if h_fit == 0 or w_fit == 0:
        return np.zeros((0, 0), dtype=np.float32)

    cropped = arr[:h_fit, :w_fit]
    rows = h_fit // patch_size
    cols = w_fit // patch_size
    reshaped = cropped.reshape(rows, patch_size, cols, patch_size)
    return reshaped.mean(axis=(1, 3))


def _patch_mean_torch(x4: torch.Tensor, patch_size: int) -> torch.Tensor:
    h, w = x4.shape[-2:]
    h_fit = (h // patch_size) * patch_size
    w_fit = (w // patch_size) * patch_size
    if h_fit == 0 or w_fit == 0:
        return x4.new_zeros((1, 1, 0, 0))
    x4 = x4[..., :h_fit, :w_fit]
    return F.avg_pool2d(x4, kernel_size=patch_size, stride=patch_size)


def _get_sobel_kernels(device, dtype):
    key = (device, dtype)
    kernels = _SOBEL_KERNELS.get(key)
    if kernels is None:
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=dtype)[None, None]
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device, dtype=dtype)[None, None]
        kernels = (sobel_x, sobel_y)
        _SOBEL_KERNELS[key] = kernels
    return kernels


def _calc_jnd_numpy(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    bg = cv2.blur(img, (5, 5))

    la_map = np.zeros_like(bg)
    mask_dark = bg <= 127
    mask_bright = bg > 127
    la_map[mask_dark] = 17 * (1 - np.sqrt(bg[mask_dark] / 127.0)) + 3
    la_map[mask_bright] = (3.0 / 128.0) * (bg[mask_bright] - 127.0) + 3

    grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    tm_map = (np.abs(grad_x) + np.abs(grad_y)) * 0.117

    return la_map + tm_map


def _calc_jnd_torch(y4: torch.Tensor) -> torch.Tensor:
    k = 5
    blur = F.avg_pool2d(y4, kernel_size=k, stride=1, padding=k // 2)

    bg = blur
    la_dark = 17.0 * (1.0 - torch.sqrt(torch.clamp(bg / 127.0, min=0.0))) + 3.0
    la_bright = (3.0 / 128.0) * (bg - 127.0) + 3.0
    la = torch.where(bg <= 127.0, la_dark, la_bright)

    sobel_x, sobel_y = _get_sobel_kernels(y4.device, y4.dtype)
    gx = F.conv2d(y4, sobel_x, padding=1)
    gy = F.conv2d(y4, sobel_y, padding=1)
    tm = (gx.abs() + gy.abs()) * 0.117

    return la + tm


def save_heatmap_2d(x2d, save_path, vmin=None, vmax=None, title=None):
    """
    x2d: torch.Tensor [H,W] or numpy [H,W]
    """
    if torch.is_tensor(x2d):
        x2d = x2d.detach().float().cpu().numpy()

    _ensure_parent_dir(save_path)

    plt.figure(figsize=(8, 6), dpi=150)
    plt.imshow(x2d, vmin=vmin, vmax=vmax)
    plt.colorbar()
    if title is not None:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_mask_2d(mask2d, save_path):
    """
    mask2d: torch.uint8/bool [H,W] or numpy
    保存为黑白图（0/255）
    """
    if torch.is_tensor(mask2d):
        mask2d = mask2d.detach().cpu().numpy()
    mask2d = (mask2d.astype(np.uint8) * 255)

    _ensure_parent_dir(save_path)
    plt.figure(figsize=(8, 6), dpi=150)
    plt.imshow(mask2d)
    plt.title("mask")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def to_tensor_4d(x, device=None):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if not torch.is_tensor(x):
        raise TypeError("input must be numpy array or torch tensor")

    if device is not None:
        x = x.to(device)

    x = x.float()

    if x.ndim == 2:
        x = x[None, None]      # [1,1,H,W]
    elif x.ndim == 3:
        x = x[None]            # [1,C,H,W]
    return x


def ssim_y_torch(y1, y2, window_size=11, C1=(0.01*255)**2, C2=(0.03*255)**2):
    # y1,y2: [1,1,H,W] float32 in [0,255]
    pad = window_size // 2
    # 用均值滤波近似高斯窗（够用且快；想更准可换高斯核conv）
    mu1 = F.avg_pool2d(y1, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(y2, window_size, stride=1, padding=pad)

    mu1_sq, mu2_sq = mu1 * mu1, mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(y1 * y1, window_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(y2 * y2, window_size, stride=1, padding=pad) - mu2_sq
    sigma12   = F.avg_pool2d(y1 * y2, window_size, stride=1, padding=pad) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()
def diff_to_ycur_and_ssim(diff_y_signed, y_ref, device=None):
    # ---- safe convert ----
    y_ref = to_tensor_4d(y_ref, device)
    diff_y_signed = to_tensor_4d(diff_y_signed, device)

    # ---- reconstruct current frame ----
    y_cur = torch.clamp(y_ref + diff_y_signed, 0.0, 255.0)

    return ssim_y_torch(y_ref, y_cur)


class PatchMaskGenerator:
    def __init__(self, patch_size=16):
        self.patch_size = patch_size

    def _calculate_luma_jnd(self, y_img):
        """ 内部辅助函数：计算 Y 分量 JND Map """
        return _calc_jnd_numpy(y_img)

    def _downsample_to_patch_score(self, pixel_diff_map):
        """
        核心优化：利用 reshape 和 mean 将像素级误差图降采样为 Patch 级评分图
        Input: (H, W)
        Output: (H/16, W/16)
        """
        return _patch_mean_numpy(pixel_diff_map, self.patch_size)

    def get_repair_mask(self, img_ref_path, img_dist_path, threshold_y=5.0, threshold_uv=8.0):
        """
        返回 (H/16, W/16) 的二值 Mask
        1 = 需要修复
        0 = 不需要修复
        """
        # 读取并转换 YUV
        bgr_ref = cv2.imread(img_ref_path)
        bgr_dist = cv2.imread(img_dist_path)
        
        if bgr_ref is None or bgr_dist is None:
            raise ValueError("图片读取失败")

        yuv_ref = cv2.cvtColor(bgr_ref, cv2.COLOR_BGR2YCrCb)
        yuv_dist = cv2.cvtColor(bgr_dist, cv2.COLOR_BGR2YCrCb)
        
        y_ref, u_ref, v_ref = cv2.split(yuv_ref)
        y_dist, u_dist, v_dist = cv2.split(yuv_dist)

        # --- 1. 计算 Y 通道感知误差 ---
        jnd_map_y = self._calculate_luma_jnd(y_ref)
        diff_y = np.abs(y_ref.astype(float) - y_dist.astype(float))
        percept_diff_y = np.maximum(0, diff_y - jnd_map_y)
        
        # 降采样得到 Patch 评分矩阵 (大小: rows x cols)
        patch_scores_y = self._downsample_to_patch_score(percept_diff_y)

        # --- 2. 计算 UV 通道感知误差 ---
        # 简单阈值法 (Chroma JND Base = 7.0)
        diff_u = np.abs(u_ref.astype(float) - u_dist.astype(float))
        diff_v = np.abs(v_ref.astype(float) - v_dist.astype(float))
        percept_diff_u = np.maximum(0, diff_u - 7.0)
        percept_diff_v = np.maximum(0, diff_v - 7.0)
        
        # 降采样 UV
        patch_scores_u = self._downsample_to_patch_score(percept_diff_u)
        patch_scores_v = self._downsample_to_patch_score(percept_diff_v)

        # --- 3. 生成 Mask ---
        # 判定逻辑：Y 误差超标 或 U 误差超标 或 V 误差超标
        # 使用位运算生成 Boolean Mask
        mask_bool = (patch_scores_y > threshold_y) | \
                    (patch_scores_u > threshold_uv) | \
                    (patch_scores_v > threshold_uv)

        # 转换为 0/1 (uint8)
        mask_uint8 = mask_bool.astype(np.uint8)

        return mask_uint8

    def get_mask_from_diff_map(self, diff_y, threshold=5.0):
        """
        输入像素级的 Y 分量差值图，输出 Patch 级的 Mask
        
        Args:
            diff_y (numpy.ndarray): 像素级差值矩阵 (H, W)，建议是 float 类型
            threshold (float): 平均误差阈值。
                               - 如果 diff_y 是原始误差 (abs(Ref-Dist))，建议设为 5.0 ~ 10.0
                               - 如果 diff_y 是感知误差 (max(0, abs-JND))，建议设为 0.1 ~ 1.0
        
        Returns:
            mask (numpy.ndarray): (H/16, W/16) 的 uint8 矩阵，1 表示需修复
        """
        patch_means = _patch_mean_numpy(diff_y, self.patch_size)
        if patch_means.size == 0:
            return patch_means.astype(np.uint8)
        return (patch_means > threshold).astype(np.uint8)
    
    def get_mask_from_diffyuv_map_torch(
            self,
            diff_y, y_ref=None, diff_u=None, diff_v=None,
            threshold_y=5.0, threshold_uv=8.0, id = 0, fid = 0
        ):
        ps = int(self.patch_size)

        device = diff_y.device if torch.is_tensor(diff_y) else None

        dy4 = to_tensor_4d(diff_y, device=device)
        du4 = to_tensor_4d(diff_u, device=device) if diff_u is not None else None
        dv4 = to_tensor_4d(diff_v, device=device) if diff_v is not None else None
        yr4 = to_tensor_4d(y_ref, device=device) if y_ref is not None else None

        if yr4 is not None:
            if yr4.shape[-2:] != dy4.shape[-2:]:
                yr4 = F.interpolate(yr4, size=dy4.shape[-2:], mode="bilinear", align_corners=False)
            jnd = _calc_jnd_torch(yr4)
            eff_y = torch.clamp(dy4 - jnd, min=0.0)
        else:
            eff_y = dy4

        means_y = _patch_mean_torch(eff_y, ps)

        means_y_2d = means_y[0, 0]
        total_blocks = int(means_y_2d.numel())
        '''if total_blocks > 0:
            count_zero = int((means_y_2d == 0).sum().item())
            count_0_1 = int(((means_y_2d > 0) & (means_y_2d <= 1)).sum().item())
            count_1_2 = int(((means_y_2d > 1) & (means_y_2d <= 2)).sum().item())
            count_2_3 = int(((means_y_2d > 2) & (means_y_2d <= 3)).sum().item())
            count_3_4 = int(((means_y_2d > 3) & (means_y_2d <= 4)).sum().item())
            count_4_5 = int(((means_y_2d > 4) & (means_y_2d <= 5)).sum().item())
            count_gt_5 = int((means_y_2d > 5).sum().item())
            total_blocks = 1
            print(
                "[means_y] id={id} total={total} "
                "zero={zero:.4f} 0-1={r01:.4f} 1-2={r12:.4f} 2-3={r23:.4f} "
                "3-4={r34:.4f} 4-5={r45:.4f} >5={rgt5:.4f}".format(
                    id=id,
                    total=total_blocks,
                    zero=count_zero / total_blocks,
                    r01=count_0_1 / total_blocks,
                    r12=count_1_2 / total_blocks,
                    r23=count_2_3 / total_blocks,
                    r34=count_3_4 / total_blocks,
                    r45=count_4_5 / total_blocks,
                    rgt5=count_gt_5 / total_blocks,
                )
            )'''

        if id == 4 and torch.any(means_y != 0):
            return torch.ones_like(means_y[0, 0], dtype=torch.uint8)

        mask = means_y > float(threshold_y)

        means_y_2d = means_y[0, 0]  # [hp, wp]
        #save_heatmap_2d(
        #    means_y_2d,
        #    save_path=f"debug/means_y_{fid}_heatmap.png",
        #    title=f"means_y (ps={ps}, thr_y={threshold_y})"
        #)
        #save_mask_2d(mask[0, 0], f"debug/{fid}_mask.png")

        if du4 is not None:
            means_u = _patch_mean_torch(du4, ps)
            mask |= (means_u > float(threshold_uv))

        if dv4 is not None:
            means_v = _patch_mean_torch(dv4, ps)
            mask |= (means_v > float(threshold_uv))

        # 返回 [hp,wp] uint8
        return mask[0,0].to(torch.uint8)


    def get_mask_from_diffyuv_map_torch_top10(
            self,
            diff_y, y_ref=None, diff_u=None, diff_v=None,
            threshold_y=5.0, threshold_uv=8.0,
            id = 0,
            top_ratio_y=0.10,   # 新增：means_y 非零中的 top 百分比
        ):
        ps = int(self.patch_size)


        # ---------- helpers ----------
        def to_4d(x, device=None):
            if x is None:
                return None
            if not torch.is_tensor(x):
                x = torch.from_numpy(x)
            if device is not None:
                x = x.to(device)
            x = x.float()
            if x.ndim == 2:
                x = x[None, None]  # [1,1,H,W]
            elif x.ndim == 3:
                x = x[None]        # [1,C,H,W]
            return x

        def patch_mean(x4):  # x4: [1,1,H,W]
            H, W = x4.shape[-2:]
            Hf = (H // ps) * ps
            Wf = (W // ps) * ps
            x4 = x4[..., :Hf, :Wf]
            return F.avg_pool2d(x4, kernel_size=ps, stride=ps)  # [1,1,H/ps,W/ps]

        def calc_jnd(y4):  # y4: [1,1,H,W] float
            k = 5
            blur = F.avg_pool2d(y4, kernel_size=k, stride=1, padding=k//2)

            bg = blur
            la_dark = 17.0 * (1.0 - torch.sqrt(torch.clamp(bg / 127.0, min=0.0))) + 3.0
            la_bright = (3.0 / 128.0) * (bg - 127.0) + 3.0
            la = torch.where(bg <= 127.0, la_dark, la_bright)

            sobel_x, sobel_y = _get_sobel_kernels(y4.device, y4.dtype)
            gx = F.conv2d(y4, sobel_x, padding=1)
            gy = F.conv2d(y4, sobel_y, padding=1)
            tm = (gx.abs() + gy.abs()) * 0.117
            return la + tm  # [1,1,H,W]

        # ---------- main ----------
        device = diff_y.device if torch.is_tensor(diff_y) else None

        dy4 = to_4d(diff_y, device=device)
        du4 = to_4d(diff_u, device=device)
        dv4 = to_4d(diff_v, device=device)
        yr4 = to_4d(y_ref,  device=device)

        if yr4 is not None:
            if yr4.shape[-2:] != dy4.shape[-2:]:
                yr4 = F.interpolate(yr4, size=dy4.shape[-2:], mode="bilinear", align_corners=False)
            jnd = calc_jnd(yr4)
            eff_y = torch.clamp(dy4 - jnd, min=0.0)
        else:
            eff_y = dy4

        means_y = patch_mean(eff_y)  # [1,1,hp,wp]
        if id == 4 and torch.any(means_y != 0):
            return torch.ones_like(means_y[0, 0], dtype=torch.uint8)

        if diff_to_ycur_and_ssim(diff_y,y_ref,device ) > 0.97:
            mask = torch.zeros_like(means_y, dtype=torch.bool)
            return mask[0, 0].to(torch.uint8)


        # --- 改动点：means_y 非零中的 top10% ---
        nz = means_y != 0
        nz_vals = means_y[nz]  # 1D
        if nz_vals.numel() == 0:
            mask = torch.zeros_like(means_y, dtype=torch.bool)
        else:
            # 需要选中的个数（至少 1 个）
            k = max(1, int(torch.ceil(torch.tensor(nz_vals.numel() * float(top_ratio_y))).item()))

            # topk 得到阈值（第 k 大的值）
            # kth = min value among top-k
            topk_vals = torch.topk(nz_vals, k=k, largest=True, sorted=False).values
            kth = topk_vals.min()

            # 只在非零区域内根据 kth 生成 mask
            mask = nz & (means_y >= kth)

        # U / V 逻辑保持：仍然用阈值 OR 进去
        if du4 is not None:
            means_u = patch_mean(du4)
            mask |= (means_u > float(threshold_uv))

        if dv4 is not None:
            means_v = patch_mean(dv4)
            mask |= (means_v > float(threshold_uv))

        return mask[0, 0].to(torch.uint8)


    def get_mask_from_diffyuv_map(self, diff_y, y_ref=None, diff_u=None, diff_v=None, threshold_y=5.0, threshold_uv=8.0):
        """
        输入像素级差值图，生成需要修复的 Patch Mask。
        
        Args:
            diff_y (numpy.ndarray): Y 分量绝对差值 |Ref - Dist|
            y_ref  (numpy.ndarray, optional): 原图 Y 分量。**强烈建议提供**，用于计算 JND 掩蔽效应。
                                             如果不提供，将使用简单的全局阈值，准确率会下降。
            diff_u (numpy.ndarray, optional): U 分量绝对差值
            diff_v (numpy.ndarray, optional): V 分量绝对差值
            threshold_y (float): 平均感知误差阈值
            threshold_uv (float): UV 平均误差阈值
        
        Returns:
            mask (numpy.ndarray): (H/16, W/16) 的 uint8 矩阵
        """
        
        # --- 内部辅助函数：计算 JND Map ---
        def _calc_jnd(img):
            return _calc_jnd_numpy(img)

        # --- 内部辅助函数：Patch 降采样求均值 ---
        def _get_patch_means(pixel_map, patch_size):
            return _patch_mean_numpy(pixel_map, patch_size)

        # ==========================================
        # 1. 处理 Y 分量 (引入 JND 逻辑)
        # ==========================================
        if y_ref is not None:
            # A. 高级模式：有参考图，计算 JND
            # 确保尺寸一致
            if y_ref.shape != diff_y.shape:
                # 容错处理：如果 ref 和 diff 尺寸不一致，尝试 resize ref
                y_ref = cv2.resize(y_ref, (diff_y.shape[1], diff_y.shape[0]))

            jnd_map = _calc_jnd(y_ref)
            
            # 关键一步：感知误差 = 实际误差 - JND容忍度
            # 只有超出 JND 的部分才算有效误差
            effective_diff_y = np.maximum(0, diff_y.astype(np.float32) - jnd_map)
        else:
            # B. 降级模式：无参考图，直接使用原始误差
            # 此时 threshold_y 可能需要设得稍微大一点，否则会误判噪声
            effective_diff_y = diff_y.astype(np.float32)

        # 计算 Y 的 Patch 均值
        means_y = _get_patch_means(effective_diff_y, self.patch_size)
        
        # 生成初始 Mask
        mask_bool = (means_y > threshold_y)

        # ==========================================
        # 2. 处理 UV 分量 (通常直接使用差值)
        # ==========================================
        # UV 的 JND 比较复杂且收益不高，工业界通常使用固定阈值
        # 所以这里直接对 diff_u/v 进行判断
        
        if diff_u is not None:
            means_u = _get_patch_means(diff_u, self.patch_size)
            mask_bool = mask_bool | (means_u > threshold_uv)
            
        if diff_v is not None:
            means_v = _get_patch_means(diff_v, self.patch_size)
            mask_bool = mask_bool | (means_v > threshold_uv)

        return mask_bool.astype(np.uint8)
