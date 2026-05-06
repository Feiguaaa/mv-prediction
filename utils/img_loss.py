import torch
import torch.nn.functional as F

# -------- warp：用像素位移MV进行grid_sample ----------

_grid_cache = {}  # (H, W, device) -> base_grid

def _get_base_grid(H, W, device):
    key = (H, W, device)
    if key not in _grid_cache:
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing='ij'
        )
        xx = xx.float()
        yy = yy.float()
        x_norm = 2.0 * (xx / (W - 1)) - 1.0
        y_norm = 2.0 * (yy / (H - 1)) - 1.0
        base_grid = torch.stack([x_norm, y_norm], dim=-1)
        _grid_cache[key] = base_grid  # 以后复用
    return _grid_cache[key]

def warp_with_mv(img, mv):
    """
    img: [B,C,H,W]
    mv:  [B,2,H/4,W/4]，单位像素
    """
    B, C, H, W = img.shape

    # 如果 mv 是低分辨率，这里再插值：
    mv = F.interpolate(mv, size=(H, W), mode='nearest')

    base_grid = _get_base_grid(H, W, img.device)  # [H,W,2]
    base_grid = base_grid.unsqueeze(0).expand(B, -1, -1, -1)  # [B,H,W,2]

    # 像素位移 -> 归一化位移
    dx = mv[:, 0, :, :]   # [B,H,W]
    dy = mv[:, 1, :, :]
    dx_norm = 2.0 * (dx / (W - 1))
    dy_norm = 2.0 * (dy / (H - 1))

    flow = torch.stack([dx_norm, dy_norm], dim=-1)  # [B,H,W,2]

    grid = base_grid + flow  # [B,H,W,2]

    return F.grid_sample(img, grid, mode='bilinear',
                         padding_mode='border', align_corners=True)

'''
def warp_with_mv(img, mv):
    """
    img: [B,C,H,W], 取自 t-1 帧，值域建议 [0,1]
    mv:  [B,2,H/4,W/4], 单位“像素”，mv[:,0]=dx (W方向右正), mv[:,1]=dy (H方向下正)
    """
    B, C, H, W = img.shape
    mv = F.interpolate(mv, scale_factor=4, mode='nearest')
    # meshgrid
    yy, xx = torch.meshgrid(
        torch.arange(H, device=img.device),
        torch.arange(W, device=img.device),
        indexing='ij'
    )
    xx = xx.float().unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)  # [B,1,H,W]
    yy = yy.float().unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)

    x_warp = xx + mv[:, 0:1, :, :]
    y_warp = yy + mv[:, 1:1+1, :, :]

    # 归一化到 [-1,1]
    x_norm = 2.0 * (x_warp / (W - 1)) - 1.0
    y_norm = 2.0 * (y_warp / (H - 1)) - 1.0
    grid = torch.stack([x_norm.squeeze(1), y_norm.squeeze(1)], dim=-1)  # [B,H,W,2]

    return F.grid_sample(img, grid, mode='bilinear', padding_mode='border', align_corners=True)
'''
# -------- SSIM：返回逐像素SSIM地图 ----------
def _gaussian_kernel(window_size=11, sigma=1.5, channels=1, device='cpu', dtype=torch.float32):
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = (g / g.sum()).unsqueeze(0).unsqueeze(0)
    kernel2d = g.transpose(2, 1) @ g
    return kernel2d.expand(channels, 1, window_size, window_size).contiguous()


def _create_window(window_size, sigma, channel, device, dtype):
    return _gaussian_kernel(window_size, sigma, channels=channel, device=device, dtype=dtype)

def ssim_map(x, y, window_size=11, sigma=1.5, C1=0.01**2, C2=0.03**2):
    """
    x,y: [B,C,H,W] 值域 [0,1]
    返回: [B,1,H,W] 的SSIM逐像素地图（对通道取均值）
    """
    B, C, H, W = x.shape
    window = _create_window(window_size, sigma, C, x.device, x.dtype)

    mu_x = F.conv2d(x, window, padding=window_size//2, groups=C)
    mu_y = F.conv2d(y, window, padding=window_size//2, groups=C)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, window, padding=window_size//2, groups=C) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=window_size//2, groups=C) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=window_size//2, groups=C) - mu_xy

    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim_c = num / (den + 1e-12)                 # [B,C,H,W]
    ssim = ssim_c.mean(dim=1, keepdim=True)
    return ssim.clamp(0.0, 1.0)

def masked_ssim_loss(img_pred, img_gt, mask, window_size=11, sigma=1.5):
    """
    img_pred, img_gt: [B,C,H,W]，值域 [0,1]
    mask: [B,1,H,W]，1=缺失区（只在这算loss）
    返回标量loss
    """
    mask = F.interpolate(mask, scale_factor=4, mode='nearest')
    ssim = ssim_map(img_pred, img_gt, window_size=window_size, sigma=sigma)  # [B,1,H,W]
    loss_map = (1.0 - ssim)
    denom = mask.sum() + 1e-6
    return loss_map.sum() / denom

def masked_l1_loss(img_pred, img_gt, mask):
    """
    img_pred, img_gt: [B,C,H,W]，值域 [0,1]
    mask: [B,1,H,W]，1=缺失区（只在这算loss）
    返回标量loss
    """
    mask = F.interpolate(mask, scale_factor=4, mode='nearest')

    l1_map = torch.abs(img_pred - img_gt)

    mask = mask.expand_as(l1_map)

    loss_map = l1_map * mask

    denom = mask.sum() + 1e-6
    return loss_map.sum() / denom


def ssim(img1, img2, window_size=11, window_sigma=1.5, C1=0.01**2, C2=0.03**2):
    """Single-scale SSIM, used internally by MS-SSIM."""
    img1 = img1.float()
    img2 = img2.float()
    device = img1.device
    _, channel, _, _ = img1.size()
    window = _create_window(window_size, window_sigma, channel, device, img1.dtype)

    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12   = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1, C2 = C1, C2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)

    return ssim_map.mean(), cs_map.mean()


def ms_ssim(img1, img2, levels=5, weight=None):
    """
    Compute MS-SSIM between two images (both in range [0,1]).

    Args:
        img1, img2: tensors of shape [B, C, H, W]
        levels: number of scales (default 5)
        weight: list of weights for each scale (default from Wang et al. 2003)

    Returns:
        Scalar tensor (mean MS-SSIM value)
    """
    
    if weight is None:
        weight = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]  # standard weights

    img1 = img1.float()
    img2 = img2.float()
    mssim = []
    mcs = []

    for _ in range(levels):
        ssim_val, cs = ssim(img1, img2)
        mssim.append(ssim_val)
        mcs.append(cs)

        # Downsample by factor 2 (average pooling)
        img1 = F.avg_pool2d(img1, kernel_size=2)
        img2 = F.avg_pool2d(img2, kernel_size=2)

    mssim = torch.stack(mssim)
    mcs = torch.stack(mcs)

    # Combine scales as in the original paper
    pow_mcs = torch.prod((mcs[:-1]) ** torch.tensor(weight[:-1], device=mcs.device))
    pow_ssim = (mssim[-1]) ** weight[-1]
    return (pow_mcs * pow_ssim).mean()


def ssim_masked(img1, img2, mask, window_size=11, window_sigma=1.5, C1=0.01**2, C2=0.03**2):
    """
    Compute SSIM only inside mask (values in [0,1]).
    img1, img2: [B, C, H, W]
    mask: [B, 1, H, W] or [B, H, W]
    """

    img1 = img1.float()
    img2 = img2.float()
    mask = mask.float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask = F.interpolate(mask, size=img1.shape[2:], mode='nearest')

    device = img1.device
    _, channel, _, _ = img1.size()
    window = _create_window(window_size, window_sigma, channel, device, img1.dtype)

    # 计算局部均值
    mu1 = F.conv2d(img1 * mask, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2 * mask, window, padding=window_size//2, groups=channel)
    mask_sum = F.conv2d(mask, window[:1], padding=window_size//2) + 1e-8
    mu1 /= mask_sum
    mu2 /= mask_sum

    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2

    # 方差项
    sigma1_sq = F.conv2d(img1*img1*mask, window, padding=window_size//2, groups=channel)/mask_sum - mu1_sq
    sigma2_sq = F.conv2d(img2*img2*mask, window, padding=window_size//2, groups=channel)/mask_sum - mu2_sq
    sigma12   = F.conv2d(img1*img2*mask, window, padding=window_size//2, groups=channel)/mask_sum - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    # 只统计 mask 内区域的 SSIM
    ssim_valid = ssim_map * mask
    mean_ssim = ssim_valid.sum() / (mask.sum() * channel + 1e-8)

    return mean_ssim


def ms_ssim_masked(img1, img2, mask, levels=5, weight=None):
    """
    Compute MS-SSIM only inside mask.
    """
    if weight is None:
        weight = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]

    mask = F.interpolate(mask, scale_factor=4, mode='nearest')
    img1 = img1.float()
    img2 = img2.float()
    mask = mask.float()

    mssim = []
    mcs = []

    for i in range(levels):
        ssim_val = ssim_masked(img1, img2, mask)
        mssim.append(ssim_val)

        # 下采样 (mask 也一起下采样)
        img1 = F.avg_pool2d(img1, 2)
        img2 = F.avg_pool2d(img2, 2)
        mask = F.avg_pool2d(mask, 2)

    mssim = torch.stack(mssim)
    mcs = mssim.clone()  # 为简化，未独立计算 cs，可略影响稳定性

    pow_mcs = torch.prod((mcs[:-1]) ** torch.tensor(weight[:-1], device=mcs.device))
    pow_ssim = (mssim[-1]) ** weight[-1]
    return (pow_mcs * pow_ssim).mean()
