import torch
import torch.nn as nn
import torch.nn.functional as F
from models.conv_lstm import ConvLSTMBlock
from models.u_net import UNetEncoder,UNetDecoder

class UNetConvLSTM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encoder = UNetEncoder(in_channels)
        #self.temporal = ConvLSTMBlock(input_channels=1024, hidden_channels=512)
        self.temporal = ConvLSTMBlock(input_channels=64, hidden_channels=64,output_channels=64)
        self.decoder = UNetDecoder()
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)
    def forward(self, x_seq):  # x_seq: (T, B, C, H, W)
        '''
        T = x_seq.shape[0]
        skip_seq = []  # 用于存储最后一帧的跳跃连接
        feature_seq = []
        for t in range(T):
            x1, x2, x3, x4, x5 = self.encoder(x_seq[t])
            if t == T - 1:
                skip_seq = [x1, x2, x3, x4]
            feature_seq.append(x5)
        feat_stack = torch.stack(feature_seq, dim=0)  # (T, B, 1024, H, W)
        temporal_out = self.temporal(feat_stack)  # (B, 512, H, W)
        dec_out = self.decoder(temporal_out, skip_seq)  # UNet 解码
        return self.final(dec_out)
        '''
        T = x_seq.shape[0]
        skip_seq = []  # 用于存储最后一帧的跳跃连接
        feature_seq = []
        for t in range(T):
            x1, x2, x3, x4, x5 = self.encoder(x_seq[t])
            skip_seq = [x1, x2, x3, x4]
            flow_feature = self.decoder(x5, skip_seq)  # UNet 解码
            feature_seq.append(flow_feature)
        feat_stack = torch.stack(feature_seq, dim=0)
        temporal_out = self.temporal(feat_stack)
        return self.final(temporal_out)

class DirectConvLSTM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 初始卷积层，用于特征提取和降维
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        
        # ConvLSTM模块
        self.temporal = ConvLSTMBlock(input_channels=128, hidden_channels=128,output_channels=128)
        
        # 上采样和输出层
        self.upsample = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, out_channels, kernel_size=1)
        )

    def forward(self, x_seq):  # x_seq: (T, B, C, H, W)
        T = x_seq.shape[0]
        feature_seq = []
        
        # 对每一帧应用初始卷积
        for t in range(T):
            features = self.init_conv(x_seq[t])
            feature_seq.append(features)
            
        # 堆叠特征并应用ConvLSTM
        feat_stack = torch.stack(feature_seq, dim=0)  # (T, B, 128, H/2, W/2)
        temporal_out = self.temporal(feat_stack)  # (B, 128, H/2, W/2)
        
        # 上采样恢复原始空间分辨率
        output = self.upsample(temporal_out)
        return output

import torchvision.models as models
class VGG16ConvLSTM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        # 0. 新增：输入转换层
        # 这个1x1卷积层的作用是将2通道的光流输入映射到3通道
        # 这样就可以把它送入标准的、在3通道RGB图像上预训练的VGG16
        # 这一层是可学习的，模型会自动学习最佳的映射方式
        self.stem = nn.Conv2d(in_channels, 3, kernel_size=1, padding=0, bias=True)
        
        # 1. 使用 VGG16 作为特征提取器（去掉 classifier）
        vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        features = list(vgg16.features.children())
        
        # 截取到 conv4_3 层 (在VGG16中是第23个模块的ReLU激活函数之后)
        # 输出特征图的通道数为 512，尺寸缩小为 H/8, W/8
        self.feature_extractor = nn.Sequential(*features[:23]) # Index 23 is ReLU, 24 makes it inclusive.
        
        # 冻结 VGG 参数（可选）
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        # 2. ConvLSTM 模块
        self.temporal = ConvLSTMBlock(input_channels=512, hidden_channels=512,output_channels=512)
        
        # 3. 上采样和输出层
        # 我们保留使用 nn.Upsample 的上采样模块，因为它本身是比转置卷积更好的实践
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x_seq):  # x_seq: (T, B, C, H, W)
        _, _, _, target_height, target_width = x_seq.shape
        T = x_seq.shape[0]
        feature_seq = []

        for t in range(T):
            # 对序列中的每一帧进行操作
            x_t = x_seq[t]  # Shape: [B, C, H, W]
            
            # 1. 通过stem层将2通道转为3通道
            x_t_3channel = self.stem(x_t) # Shape: [B, 3, H, W]
            
            # 2. 提取深层特征
            features = self.feature_extractor(x_t_3channel)  # Shape: [B, 512, H/8, W/8]
            feature_seq.append(features)

        feat_stack = torch.stack(feature_seq, dim=0)  # (T, B, 512, H/8, W/8)
        temporal_out = self.temporal(feat_stack)      # (B, 512, H/8, W/8)

        output = self.upsample(temporal_out)          # (B, out_channels, H, W)
        if output.shape[2] != target_height or output.shape[3] != target_width:
            output = F.interpolate(output,
                                   size=(target_height, target_width),
                                   mode='bilinear',
                                   align_corners=True)
        return output

from torchvision.models import resnet18
class ResNetConvLSTM(nn.Module):
    def __init__(self, in_channels, out_channels, pretrained=True):
        super().__init__()
        # 使用ResNet作为特征提取器
        self.resnet = resnet18(pretrained=pretrained)
        
        # 修改第一层卷积的输入通道数以匹配光流输入
        if in_channels != 3:
            self.resnet.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, 
                                         stride=2, padding=3, bias=False)
        
        # 移除最后的全连接层和平均池化层
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-2])
        self.temporal = ConvLSTMBlock(input_channels=512, hidden_channels=128,output_channels=64)
        
        # 上采样部分改为动态结构
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)
    def forward(self, x_seq):  # x_seq: (T, B, C, H, W)
        T, B, C, H, W = x_seq.shape
        feature_seq = []
        
        # 对每一帧应用ResNet特征提取
        for t in range(T):
            features = self.resnet(x_seq[t])  # (B, C, H/32, W/32)
            feature_seq.append(features)
        
        # 堆叠特征并应用ConvLSTM
        feat_stack = torch.stack(feature_seq, dim=0)  # (T, B, C, H/32, W/32)
        temporal_out = self.temporal(feat_stack)  # (B, C, H/32, W/32)
        # 动态上采样到原始尺寸
        output = F.interpolate(
            temporal_out, 
            size=(H, W), 
            mode='bilinear', 
            align_corners=True
        )  # (B, C, H, W)
        output = self.final(output)
        return output

import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveFlowPredictor(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        # 共享的初始卷积层（兼容2D和3D输入）
        self.init_conv = nn.Conv3d(in_channels, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.bn1 = nn.BatchNorm3d(64)
        
        # 时空特征提取模块（根据T动态选择）
        self.time_aware_blocks = nn.ModuleList([
            nn.Sequential(  # T=1时使用的2D卷积
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            ),
            nn.Sequential(  # T>=2时使用的3D卷积
                nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
                nn.BatchNorm3d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 2, 2))  # 仅下采样空间维度
            )
        ])
        
        # 后续处理层
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        # 输入 x: (T, B, C, H, W)
        T = x.size(0)
        x = x.permute(1, 2, 0, 3, 4)  # (B, C, T, H, W)
        
        # 初始卷积（兼容T=1）
        x = F.relu(self.bn1(self.init_conv(x)))  # (B, 64, T, H, W)
        
        # 根据T选择分支
        if T == 1:
            # 单帧模式：压缩时间维度，转为2D
            x = x.squeeze(2)  # (B, 64, H, W)
            x = self.time_aware_blocks[0](x)  # 2D处理
        else:
            # 多帧模式：3D处理
            x = self.time_aware_blocks[1](x)  # (B, 128, T, H/2, W/2)
            x = x.mean(dim=2)  # 沿时间维度平均 (B, 128, H/2, W/2)
        
        # 解码器（统一为2D）
        return self.decoder(x)  # (B, out_channels, H, W)


# ====================================================================================
# 辅助模块 (Helper Modules)
# ====================================================================================

class EncoderBlock2D(nn.Module):
    """2D编码器块，用于单帧输入 (T=1)"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv_block(x)
        pooled = self.pool(skip)
        return pooled, skip

class EncoderBlock3D(nn.Module):
    """3D编码器块，用于多帧输入 (T>=2)"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2)) # 只在空间维度下采样

    def forward(self, x):
        skip = self.conv_block(x)
        pooled = self.pool(skip)
        return pooled, skip

class DecoderBlock(nn.Module):
    """解码器块，通过跳跃连接融合特征"""
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv_block = nn.Sequential(
            # 输入通道为上采样特征+跳跃连接特征
            nn.Conv2d(in_channels // 2 + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.upconv(x)
        # 保证维度匹配，防止奇数尺寸问题
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]
        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                      diffY // 2, diffY - diffY // 2])
        x = torch.cat([x, skip], dim=1)
        return self.conv_block(x)
        
# ====================================================================================
# 增强版光流预测模型 (Enhanced Model)
# ====================================================================================

class EnhancedAdaptiveFlowPredictor(nn.Module):
    def __init__(self, in_channels, out_channels, base_channels=96):
        """
        初始化增强版模型.
        :param in_channels: 输入通道数 (e.g., 3 for RGB)
        :param out_channels: 输出通道数 (e.g., 2 for optical flow)
        :param base_channels: 基础通道数，控制网络宽度
        """
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        # 1. 初始共享卷积层
        self.init_conv = nn.Conv3d(in_channels, c1, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.init_bn = nn.BatchNorm3d(c1)

        # 2. 2D 编码器 (T=1)
        self.encoder_2d_1 = EncoderBlock2D(c1, c1)
        self.encoder_2d_2 = EncoderBlock2D(c1, c2)
        self.bottleneck_2d = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(c3), nn.ReLU(inplace=True),
            nn.Conv2d(c3, c3, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(c3), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        # 3. 3D 编码器 (T>=2)
        self.encoder_3d_1 = EncoderBlock3D(c1, c1)
        self.encoder_3d_2 = EncoderBlock3D(c1, c2)
        self.bottleneck_3d = nn.Sequential(
            nn.Conv3d(c2, c3, kernel_size=(3, 3, 3), padding=1, bias=False), nn.BatchNorm3d(c3), nn.ReLU(inplace=True),
            nn.Conv3d(c3, c3, kernel_size=(3, 3, 3), padding=1, bias=False), nn.BatchNorm3d(c3), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2))
        )

        # 4. 改进的时间融合模块
        self.temporal_fusion = nn.Sequential(
            # 使用3D卷积学习加权融合时间特征
            nn.Conv3d(c3, c3, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(c3),
            nn.ReLU(inplace=True),
        )

        # 5. 解码器
        self.decoder_1 = DecoderBlock(c3, c2, c2)
        self.decoder_2 = DecoderBlock(c2, c1, c1)
        self.decoder_3 = DecoderBlock(c1, c1, c1) # 解码与初始特征融合

        # 6. 最终输出层
        self.final_conv = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x):
        # 输入 x: (T, B, C, H, W)
        T = x.size(0)
        x = x.permute(1, 2, 0, 3, 4)  # (B, C, T, H, W)

        # 初始卷积
        init_feat_3d = F.relu(self.init_bn(self.init_conv(x))) # (B, c1, T, H, W)

        # --- 编码路径 ---
        if T == 1:
            # 2D路径
            init_feat_2d = init_feat_3d.squeeze(2) # (B, c1, H, W)
            e1_out, skip1 = self.encoder_2d_1(init_feat_2d) # (B, c1, H/2, W/2)
            e2_out, skip2 = self.encoder_2d_2(e1_out)      # (B, c2, H/4, W/4)
            bottleneck_out = self.bottleneck_2d(e2_out)   # (B, c3, H/8, W/8)
            
            # 为了与解码器统一，将初始2D特征赋给skip0
            skip0 = init_feat_2d

        else: # T >= 2
            # 3D路径
            e1_out, skip1_3d = self.encoder_3d_1(init_feat_3d) # (B, c1, T, H/2, W/2)
            e2_out, skip2_3d = self.encoder_3d_2(e1_out)      # (B, c2, T, H/4, W/4)
            bottleneck_out_3d = self.bottleneck_3d(e2_out)   # (B, c3, T, H/8, W/8)
            
            # === 改进的时间融合 ===
            fused_bottleneck_3d = self.temporal_fusion(bottleneck_out_3d)
            # 全局平均池化, 塌缩时间维度
            bottleneck_out = fused_bottleneck_3d.mean(dim=2) # (B, c3, H/8, W/8)
            
            # 将3D的skip特征在时间维度上平均，以用于2D解码器
            skip0 = init_feat_3d.mean(dim=2)
            skip1 = skip1_3d.mean(dim=2)
            skip2 = skip2_3d.mean(dim=2)

        # --- 解码路径 (统一为2D) ---
        d1 = self.decoder_1(bottleneck_out, skip2) # (B, c2, H/4, W/4)
        d2 = self.decoder_2(d1, skip1)             # (B, c1, H/2, W/2)
        d3 = self.decoder_3(d2, skip0)             # (B, c1, H, W)
        
        return self.final_conv(d3)