import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

# --- 辅助模块 (保持不变) ---
class SConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(True)
        )
    def forward(self, x): return self.conv(x)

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

# ==============================================================================
#  1. 双头预测模型 (DUAL-HEAD PREDICTION MODEL)
# ==============================================================================
class PartitionAwareMVPredictor(nn.Module):
    """
    一个能感知块大小的、更先进的MV预测模型。
    它同时预测MV和块的分割图。
    """
    def __init__(self, in_channels=6, num_unified_classes=4):
        # in_channels = 2 (MV) + 4 (One-Hot Partition Map) = 6
        super(PartitionAwareMVPredictor, self).__init__()
        
        # 头1: 密集MV预测头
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
        self.out_conv = nn.Conv2d(32, 2, kernel_size=1)

        # 头2: 统一分割预测头
        self.senc1 = SConvBlock(4, 32)
        self.spool1 = nn.MaxPool2d(2)
        self.senc2 = SConvBlock(32, 64)
        #self.spool2 = nn.MaxPool2d(2)
        #self.sbottleneck = SConvBlock(64, 128)

        #self.upconv_part2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        #self.dec_part2 = SConvBlock(128, 64)
        self.upconv_part1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec_part1 = SConvBlock(64, 32)
        self.out_conv_part = nn.Conv2d(32, num_unified_classes, kernel_size=1)

    def forward(self, past_mv, past_partition_map_one_hot):
        # 将运动信息和结构信息在通道维度上拼接
        x = torch.cat([past_mv, past_partition_map_one_hot], dim=1)
        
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
        
        predicted_dense_mv = self.out_conv(d1) # (N, 2, H, W)

        # 统一分割预测路径
        se1 = self.senc1(past_partition_map_one_hot)
        se2 = self.senc2(self.spool1(se1))
        #sb = self.sbottleneck(self.spool2(se2))
        #d_part2 = self.dec_part2(torch.cat([self.upconv_part2(sb), se2], dim=1))
        d_part1 = self.dec_part1(torch.cat([self.upconv_part1(se2), se1], dim=1))
        predicted_unified_logits = self.out_conv_part(d_part1)

        return predicted_dense_mv, predicted_unified_logits

# ==============================================================================
#  2. 后处理函数 (POST-PROCESSING FUNCTION)
# ==============================================================================
def post_process_to_aggregate(dense_mv, partition_logits):
    """
    将密集的MV预测和分割图结合，生成最终的块状MV场。
    修改为按4x4块遍历，统计16种类型中的多数类型，并相应处理MV。
    """
    N, C, H, W = dense_mv.shape
    device = dense_mv.device
    num_classes = partition_logits.shape[1]

    # 1. 将Logits转换为One-Hot编码的概率图，以便进行池化投票
    partition_map_pixelwise = torch.argmax(partition_logits, dim=1)  # (N, H, W)
    one_hot_map = F.one_hot(partition_map_pixelwise, num_classes=num_classes).permute(0, 3, 1, 2).float()

    # 2. 初始化最终输出
    final_block_mv = torch.zeros_like(dense_mv)
    
    # 3. 按4x4块遍历
    for n in range(N):
        for i in range(0, H, 4):
            for j in range(0, W, 4):
                # 获取当前4x4块的区域
                i_end = min(i + 4, H)
                j_end = min(j + 4, W)
                
                # 统计这16个像素中最多的类型
                block_types = partition_map_pixelwise[n, i:i_end, j:j_end]
                unique_types, counts = torch.unique(block_types, return_counts=True)
                majority_type = unique_types[torch.argmax(counts)]
                
                # 根据多数类型处理MV
                if majority_type == 1:  # 16x16块
                    # 检查是否完整16x16块（需要16个4x4块都同意）
                    # 这里简化为当前4x4块决定，实际可能需要更复杂的逻辑
                    # 计算16x16区域的平均MV
                    i_16 = (i // 4) * 4
                    j_16 = (j // 4) * 4
                    i_16_end = min(i_16 + 4, H)
                    j_16_end = min(j_16 + 4, W)
                    
                    mv_block = dense_mv[n, :, i_16:i_16_end, j_16:j_16_end]
                    avg_mv = torch.mean(mv_block.reshape(C, -1), dim=1)
                    final_block_mv[n, :, i:i_end, j:j_end] = avg_mv.view(C, 1, 1)
                
                elif majority_type == 2:  # 8x8块
                    # 分成4个4x4子块，分别计算平均MV
                    i_8 = (i // 2) * 2
                    j_8 = (j // 2) * 2
                    
                    for sub_i in [i_8, i_8 + 2]:
                        for sub_j in [j_8, j_8 + 2]:
                            sub_i_end = min(sub_i + 2, H)
                            sub_j_end = min(sub_j + 2, W)
                            
                            mv_subblock = dense_mv[n, :, sub_i:sub_i_end, sub_j:sub_j_end]
                            avg_submv = torch.mean(mv_subblock.reshape(C, -1), dim=1)
                            final_block_mv[n, :, sub_i:sub_i_end, sub_j:sub_j_end] = avg_submv.view(C, 1, 1)
                
                else:  # 4x4块或其他类型
                    # 直接取当前4x4块的平均MV
                    mv_block = dense_mv[n, :, i:i_end, j:j_end]
                    #avg_mv = torch.mean(mv_block.view(C, -1), dim=1)
                    final_block_mv[n, :, i:i_end, j:j_end] = mv_block

    return final_block_mv

import torch
import torch.nn.functional as F
def post_process_to_aggregate_optimized(dense_mv, partition_logits):
    """
    一个完全向量化的、高效的后处理版本。
    它使用池化和掩码操作来替代for循环，可以在GPU上并行执行。
    """
    N, C, H, W = dense_mv.shape
    num_classes = partition_logits.shape[1]
    device = dense_mv.device

    # --- 1. 并行投票：一次性找出所有4x4块的多数分区类型 ---
    # a. 将Logits转换为逐像素的类别图
    partition_map_pixelwise = torch.argmax(partition_logits, dim=1)  # (N, H, W)
    
    # b. 使用平均池化在one-hot图上进行高效投票
    #    这等价于计算每个4x4块中，各类别的占比
    one_hot_map = F.one_hot(partition_map_pixelwise, num_classes=num_classes).permute(0, 3, 1, 2).float()
    # votes_per_block 的维度是 (N, num_classes, H/4, W/4)
    votes_per_block = F.avg_pool2d(one_hot_map, kernel_size=4, stride=4, ceil_mode=True)
    
    # c. 找到每个块的多数类型
    # majority_type_map 的维度是 (N, H/4, W/4)
    majority_type_map = torch.argmax(votes_per_block, dim=1)

    # --- 2. 并行计算MV：预先计算出所有分区类型对应的MV处理结果 ---
    # a. 对应 "else" 分支 (4x4处理): 直接复制原始MV
    #    注意：您原始代码中注释掉了平均值计算，采用了直接复制，我们在此复现该逻辑。
    mv_for_4x4_type = dense_mv

    # b. 对应 "16x16" 分支: 对4x4块求平均值
    #    我们用一个4x4的平均池化来实现
    pooled_mv_4x4 = F.avg_pool2d(dense_mv, kernel_size=4, stride=4, ceil_mode=True)
    #    然后用最近邻插值将结果广播回原始分辨率
    mv_for_16x16_type = F.interpolate(pooled_mv_4x4, scale_factor=4, mode='nearest')[:, :, :H, :W]

    # c. 对应 "8x8" 分支: 对2x2块求平均值
    #    我们用一个2x2的平均池化来实现
    pooled_mv_8x8 = F.avg_pool2d(dense_mv, kernel_size=2, stride=2, ceil_mode=True)
    mv_for_8x8_type = F.interpolate(pooled_mv_8x8, scale_factor=2, mode='nearest')[:, :, :H, :W]

    # --- 3. 并行组合：使用掩码根据投票结果选择正确的MV ---
    # a. 将低分辨率的多数类型图上采样到原始分辨率，以便创建掩码
    majority_map_full_res = F.interpolate(majority_type_map.float().unsqueeze(1), scale_factor=4, mode='nearest')[:, :, :H, :W]
    
    # b. 创建对应每个分区类型的掩码
    mask_16x16 = (majority_map_full_res == 1).expand_as(dense_mv)
    mask_8x8 = (majority_map_full_res == 2).expand_as(dense_mv)
    # “其他”类型的掩码，包括了类型0和其他所有未明确处理的类型
    mask_others = ~ (mask_16x16 | mask_8x8)

    # c. 使用 torch.where 高效地组合最终结果
    final_block_mv = torch.zeros_like(dense_mv)
    final_block_mv = torch.where(mask_16x16, mv_for_16x16_type, final_block_mv)
    final_block_mv = torch.where(mask_8x8, mv_for_8x8_type, final_block_mv)
    final_block_mv = torch.where(mask_others, mv_for_4x4_type, final_block_mv)

    return final_block_mv