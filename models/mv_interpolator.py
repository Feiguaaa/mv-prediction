import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
from scipy.ndimage import distance_transform_edt

# ==============================================================================
#  1. 前向外推 (FORWARD EXTRAPOLATION via Splatting)
# ==============================================================================
def forward_extrapolate_mv(past_mv):
    """
    利用过去的运动(past_mv)进行前向Warping，来预测下一帧的MV。
    这提供了基于“运动惯性”的预测。
    """
    N, C, H, W = past_mv.shape
    device = past_mv.device

    accumulator = torch.zeros_like(past_mv)
    counter = torch.zeros(N, 1, H, W, device=device)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, H, device=device).float(),
        torch.arange(0, W, device=device).float(),
        indexing='ij'
    )

    # 目标坐标 = 源坐标 + 过去运动
    target_x = grid_x + past_mv[:, 0, :, :]
    target_y = grid_y + past_mv[:, 1, :, :]

    # --- (Splatting, Conflict Resolution, Hole Filling logic is the same) ---
    target_x_int = torch.round(target_x).long()
    target_y_int = torch.round(target_y).long()
    mask = (target_x_int >= 0) & (target_x_int < W) & (target_y_int >= 0) & (target_y_int < H)
    for n in range(N):
        valid_mask = mask[n]
        if not valid_mask.any(): continue
        valid_target_x = target_x_int[n][valid_mask]
        valid_target_y = target_y_int[n][valid_mask]
        valid_past_mv = past_mv[n][:, valid_mask]
        target_indices = valid_target_y * W + valid_target_x
        accumulator[n, 0].view(-1).scatter_add_(0, target_indices, valid_past_mv[0])
        accumulator[n, 1].view(-1).scatter_add_(0, target_indices, valid_past_mv[1])
        counter[n, 0].view(-1).scatter_add_(0, target_indices, torch.ones_like(target_indices, dtype=torch.float))
    counter_mask = counter == 0
    counter[counter_mask] = 1.0
    extrapolated_mv = accumulator / counter
    hole_mask = counter_mask.squeeze(1)
    if hole_mask.any():
        for n in range(N):
            if not hole_mask[n].any(): continue
            filled_mask = ~hole_mask[n].cpu().numpy()
            _, indices = distance_transform_edt(filled_mask, return_indices=True)
            filled_mv_x = torch.from_numpy(extrapolated_mv[n, 0].cpu().numpy()[tuple(indices)]).to(device)
            filled_mv_y = torch.from_numpy(extrapolated_mv[n, 1].cpu().numpy()[tuple(indices)]).to(device)
            extrapolated_mv[n, 0][hole_mask[n]] = filled_mv_x[hole_mask[n]]
            extrapolated_mv[n, 1][hole_mask[n]] = filled_mv_y[hole_mask[n]]
    return extrapolated_mv

# ==============================================================================
#  2. 后向外推 (BACKWARD EXTRAPOLATION via Splatting) - 新增函数!
# ==============================================================================
def backward_extrapolate_mv(future_mv):
    """
    利用未来的运动(future_mv)进行“反向”前向Warping，来预测当前帧的MV。
    这提供了基于“运动目的”的预测。
    """
    N, C, H, W = future_mv.shape
    device = future_mv.device

    accumulator = torch.zeros_like(future_mv)
    counter = torch.zeros(N, 1, H, W, device=device)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, H, device=device).float(),
        torch.arange(0, W, device=device).float(),
        indexing='ij'
    )

    # 【关键区别】
    # 目标坐标 = 源坐标 - 未来运动 (将运动信息“推”回过去)
    target_x = grid_x - future_mv[:, 0, :, :]
    target_y = grid_y - future_mv[:, 1, :, :]

    # --- (Splatting, Conflict Resolution, Hole Filling logic is identical) ---
    target_x_int = torch.round(target_x).long()
    target_y_int = torch.round(target_y).long()
    mask = (target_x_int >= 0) & (target_x_int < W) & (target_y_int >= 0) & (target_y_int < H)
    for n in range(N):
        valid_mask = mask[n]
        if not valid_mask.any(): continue
        valid_target_x = target_x_int[n][valid_mask]
        valid_target_y = target_y_int[n][valid_mask]
        # 注意：这里我们推送的是 future_mv 的值
        valid_future_mv = future_mv[n][:, valid_mask]
        target_indices = valid_target_y * W + valid_target_x
        accumulator[n, 0].view(-1).scatter_add_(0, target_indices, valid_future_mv[0])
        accumulator[n, 1].view(-1).scatter_add_(0, target_indices, valid_future_mv[1])
        counter[n, 0].view(-1).scatter_add_(0, target_indices, torch.ones_like(target_indices, dtype=torch.float))
    counter_mask = counter == 0
    counter[counter_mask] = 1.0
    extrapolated_mv = accumulator / counter
    hole_mask = counter_mask.squeeze(1)
    if hole_mask.any():
        for n in range(N):
            if not hole_mask[n].any(): continue
            filled_mask = ~hole_mask[n].cpu().numpy()
            _, indices = distance_transform_edt(filled_mask, return_indices=True)
            filled_mv_x = torch.from_numpy(extrapolated_mv[n, 0].cpu().numpy()[tuple(indices)]).to(device)
            filled_mv_y = torch.from_numpy(extrapolated_mv[n, 1].cpu().numpy()[tuple(indices)]).to(device)
            extrapolated_mv[n, 0][hole_mask[n]] = filled_mv_x[hole_mask[n]]
            extrapolated_mv[n, 1][hole_mask[n]] = filled_mv_y[hole_mask[n]]
    return extrapolated_mv


def warp_mv(data_field_to_warp, motion_vector):
    """
    Warps a data field (in this case, a motion vector field) using another motion vector field.
    
    This function is generic. It uses the `motion_vector` to create a sampling grid 
    and then samples from the `data_field_to_warp`.

    :param data_field_to_warp: The data to be warped (e.g., future_mv F_{i -> i+1}).
                               Shape: (N, 2, H, W).
    :param motion_vector: The flow field that defines the warping (e.g., past_mv F_{i-2 -> i-1}).
                          Shape: (N, 2, H, W).
    :return: The warped data field. Shape: (N, 2, H, W).
    """
    N, C, H, W = data_field_to_warp.shape
    
    # Create a base grid of pixel coordinates [-1, 1] is not needed here
    # We create a grid of absolute integer coordinates (0, 1, 2...)
    xx = torch.arange(0, W, device=data_field_to_warp.device).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H, device=data_field_to_warp.device).view(-1, 1).repeat(1, W)
    grid = torch.stack([xx, yy], dim=0).float()
    grid = grid.unsqueeze(0).repeat(N, 1, 1, 1)

    # The sampling grid indicates the location in `data_field_to_warp` from which to sample.
    # This location is the current pixel's position (from grid) plus its motion (from motion_vector).
    sampling_grid = grid + motion_vector
    
    # grid_sample requires coordinates to be normalized to the range [-1, 1].
    sampling_grid[:, 0, :, :] = 2 * (sampling_grid[:, 0, :, :] / (W - 1)) - 1
    sampling_grid[:, 1, :, :] = 2 * (sampling_grid[:, 1, :, :] / (H - 1)) - 1
    
    # The grid needs to be in (N, H, W, 2) format for grid_sample.
    sampling_grid = sampling_grid.permute(0, 2, 3, 1)
    
    # Perform the warping
    warped_field = F.grid_sample(
        data_field_to_warp, 
        sampling_grid, 
        mode='bilinear', 
        padding_mode='border', 
        align_corners=False
    )
    
    return warped_field

class ConvBlock(nn.Module):
    """A basic convolutional block: Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class MVInterpolatorUNet(nn.Module):
    """
    A U-Net model that interpolates a missing Motion Vector (MV) field
    using only past and future MVs. (FIXED VERSION)
    """
    def __init__(self, in_channels=4, out_channels=2):
        """
        :param in_channels: Total input channels. Default is 4:
                           2 (past_mv) + 2 (warped_future_mv).
        :param out_channels: Must be 2 for the predicted MV.
        """
        super(MVInterpolatorUNet, self).__init__()
        
        # Encoder Path
        self.enc1 = ConvBlock(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)  # This pooling layer was missing in the previous forward pass
        self.bottleneck = ConvBlock(128, 256)

        # Decoder Path
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128) # Input channels = 128 (from upconv) + 128 (from e3 skip)
        
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)  # Input channels = 64 (from upconv) + 64 (from e2 skip)
        
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32)   # Input channels = 32 (from upconv) + 32 (from e1 skip)

        # Output Layer
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, past_mv, future_mv):
        # 1. Warp the future MV field using the past MV field.
        #warped_future_mv = warp_mv(future_mv, past_mv)
        warped_future_mv = future_mv

        # 2. Concatenate the aligned motion information.
        x = torch.cat([past_mv, warped_future_mv], dim=1)
        
        # 3. Pass through the U-Net for fusion and prediction.
        # --- Encoder ---
        # Input shape: (N, 4, H, W)
        e1 = self.enc1(x)                # (N, 32, H, W)
        p1 = self.pool1(e1)              # (N, 32, H/2, W/2)
        
        e2 = self.enc2(p1)               # (N, 64, H/2, W/2)
        p2 = self.pool2(e2)              # (N, 64, H/4, W/4)
        
        e3 = self.enc3(p2)               # (N, 128, H/4, W/4)
        p3 = self.pool3(e3)              # (N, 128, H/8, W/8) <-- BUG FIX: This was missing
        
        b = self.bottleneck(p3)          # (N, 256, H/8, W/8)

        # --- Decoder with skip connections ---
        d3 = self.upconv3(b)             # (N, 128, H/4, W/4)
        # Concatenate with e3. Both are (N, 128, H/4, W/4). Now it matches.
        e3_resized = F.interpolate(e3, size=d3.shape[2:], mode='bilinear', align_corners=True)
        d3 = torch.cat([d3, e3_resized], dim=1)
        #d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)               # (N, 128, H/4, W/4)

        d2 = self.upconv2(d3)             # (N, 64, H/2, W/2)
        #d2 = torch.cat([d2, e2], dim=1)
        e2_resized = F.interpolate(e2, size=d2.shape[2:], mode='bilinear', align_corners=True)
        d2 = torch.cat([d2, e2_resized], dim=1)
        d2 = self.dec2(d2)               # (N, 64, H/2, W/2)
        
        d1 = self.upconv1(d2)             # (N, 32, H, W)
        #d1 = torch.cat([d1, e1], dim=1)
        e1_resized = F.interpolate(e1, size=d1.shape[2:], mode='bilinear', align_corners=True)
        d1 = torch.cat([d1, e1_resized], dim=1)
        d1 = self.dec1(d1)               # (N, 32, H, W)
        
        predicted_mv = self.out_conv(d1) # (N, 2, H, W)
        
        return predicted_mv


class FusionUNet_V2(nn.Module):
    """
    一个融合了“前向外推”和“后向外推”结果的U-Net模型。
    """
    def __init__(self, in_channels=4, out_channels=2):
        super(FusionUNet_V2, self).__init__()
        self.enc1 = ConvBlock(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(64, 128)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, past_mv, future_mv):
        # 1. 预处理：生成两个基于外推的预测场
        forward_prediction = forward_extrapolate_mv(past_mv)
        backward_prediction = backward_extrapolate_mv(future_mv)

        # 2. 融合：将两个预测场在通道上拼接
        x = torch.cat([forward_prediction, backward_prediction], dim=1)

        # 3. U-Net决策：学习如何最好地结合这两个“第一性原理”预测
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.upconv2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.upconv1(d2), e1], dim=1))
        
        final_prediction = self.out_conv(d1)
        return final_prediction


class MVUniPredUNet(nn.Module):
    """
    A U-Net model that interpolates a missing Motion Vector (MV) field
    using only past and future MVs. (FIXED VERSION)
    """
    def __init__(self, in_channels=2, out_channels=2):
        """
        :param in_channels: Total input channels. Default is 4:
                           2 (past_mv) + 2 (warped_future_mv).
        :param out_channels: Must be 2 for the predicted MV.
        """
        super(MVUniPredUNet, self).__init__()
        
        # Encoder Path
        self.enc1 = ConvBlock(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)  # This pooling layer was missing in the previous forward pass
        self.bottleneck = ConvBlock(128, 256)

        # Decoder Path
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128) # Input channels = 128 (from upconv) + 128 (from e3 skip)
        
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)  # Input channels = 64 (from upconv) + 64 (from e2 skip)
        
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32)   # Input channels = 32 (from upconv) + 32 (from e1 skip)

        # Output Layer
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, past_mv):

        # 2. Concatenate the aligned motion information.
        x = past_mv #torch.cat([past_mv, warped_future_mv], dim=1)
        
        # 3. Pass through the U-Net for fusion and prediction.
        # --- Encoder ---
        # Input shape: (N, 4, H, W)
        e1 = self.enc1(x)                # (N, 32, H, W)
        p1 = self.pool1(e1)              # (N, 32, H/2, W/2)
        
        e2 = self.enc2(p1)               # (N, 64, H/2, W/2)
        p2 = self.pool2(e2)              # (N, 64, H/4, W/4)
        
        e3 = self.enc3(p2)               # (N, 128, H/4, W/4)
        p3 = self.pool3(e3)              # (N, 128, H/8, W/8) <-- BUG FIX: This was missing
        
        b = self.bottleneck(p3)          # (N, 256, H/8, W/8)

        # --- Decoder with skip connections ---
        d3 = self.upconv3(b)             # (N, 128, H/4, W/4)
        # Concatenate with e3. Both are (N, 128, H/4, W/4). Now it matches.
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)               # (N, 128, H/4, W/4)

        d2 = self.upconv2(d3)             # (N, 64, H/2, W/2)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)               # (N, 64, H/2, W/2)
        
        d1 = self.upconv1(d2)             # (N, 32, H, W)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)               # (N, 32, H, W)
        
        predicted_mv = self.out_conv(d1) # (N, 2, H, W)
        
        return predicted_mv