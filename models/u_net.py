import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- DoubleConv for UNet ----
class DoubleConv(nn.Module):
    """两个连续的卷积 + ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)

# ---- Full UNet, extract final bottleneck features ----
class UNet(nn.Module):
    def __init__(self, n_channels, n_classes):
        super().__init__()
        self.down1 = DoubleConv(n_channels, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)
        self.bottleneck = DoubleConv(512, 1024)

        self.pool = nn.MaxPool2d(2)

        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.upconv1 = DoubleConv(1024, 512)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.upconv2 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.upconv3 = DoubleConv(256, 128)

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.upconv4 = DoubleConv(128, 64)

        self.final = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        # 编码路径
        x1 = self.down1(x)  # 64
        x2 = self.down2(self.pool(x1))  # 128

        x3 = self.down3(self.pool(x2))  # 256
        x4 = self.down4(self.pool(x3))
        
        # Bottleneck
        x5 = self.bottleneck(self.pool(x4))

        # 解码路径
        x = self.up1(x5)
        x = self.upconv1(torch.cat([x, x4], dim=1))
        x = self.up2(x)
        x = self.upconv2(torch.cat([x, x3], dim=1))
        x = self.up3(x)
        x = self.upconv3(torch.cat([x, x2], dim=1))
        x = self.up4(x)
        x = self.upconv4(torch.cat([x, x1], dim=1))

        return self.final(x)

class UNetEncoder(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.down1 = DoubleConv(in_channels, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)
        self.bottleneck = DoubleConv(512, 1024)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.down4(self.pool(x3))
        x5 = self.bottleneck(self.pool(x4))
        return x1, x2, x3, x4, x5
'''
class UNetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up0 = nn.ConvTranspose2d(1024, 512, 2, 2)

        self.up1 = nn.ConvTranspose2d(512, 512, 2, 2)
        self.conv1 = DoubleConv(512 + 512, 256)

        self.up2 = nn.ConvTranspose2d(256, 256, 2, 2)
        self.conv2 = DoubleConv(256 + 256, 128)

        self.up3 = nn.ConvTranspose2d(128, 128, 2, 2)
        self.conv3 = DoubleConv(128 + 128, 64)

        self.up4 = nn.ConvTranspose2d(64, 64, 2, 2)
        self.conv4 = DoubleConv(64 + 64, 64)

    def forward(self, x, skips):
        x1, x2, x3, x4 = skips
        x = self.up0(x)
        x = self.up1(x)
        x = F.interpolate(x, size=x4.shape[2:], mode="bilinear", align_corners=False)
        x = self.conv1(torch.cat([x, x4], dim=1))

        x = self.up2(x)
        x = F.interpolate(x, size=x3.shape[2:], mode="bilinear", align_corners=False)
        x = self.conv2(torch.cat([x, x3], dim=1))

        x = self.up3(x)
        x = F.interpolate(x, size=x2.shape[2:], mode="bilinear", align_corners=False)
        x = self.conv3(torch.cat([x, x2], dim=1))

        x = self.up4(x)
        x = F.interpolate(x, size=x1.shape[2:], mode="bilinear", align_corners=False)
        x = self.conv4(torch.cat([x, x1], dim=1))

        return x
'''
class UNetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 第1个解码阶段: 对应编码器 x4
        # 输入来自 bottleneck (1024通道), 输出为 512 通道, 以便和 x4 (512通道) 拼接
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(512 + 512, 256) # 512(up) + 512(skip) -> 256

        # 第2个解码阶段: 对应编码器 x3
        # 输入来自上一个卷积块 (256通道), 输出为 256 通道, 以便和 x3 (256通道) 拼接
        self.up2 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(256 + 256, 128) # 256(up) + 256(skip) -> 128

        # 第3个解码阶段: 对应编码器 x2
        # 输入来自上一个卷积块 (128通道), 输出为 128 通道, 以便和 x2 (128通道) 拼接
        self.up3 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(128 + 128, 64)  # 128(up) + 128(skip) -> 64

        # 第4个解码阶段: 对应编码器 x1
        # 输入来自上一个卷积块 (64通道), 输出为 64 通道, 以便和 x1 (64通道) 拼接
        self.up4 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(64 + 64, 64)   # 64(up) + 64(skip) -> 64 (最终输出)


    def forward(self, bottleneck, skips):
        # skips 是一个包含 x1, x2, x3, x4 的元组或列表
        x1, x2, x3, x4 = skips

        # 解码阶段 1
        x = self.up1(bottleneck) # 上采样
        x = F.interpolate(x, size=x4.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x4], dim=1) # 拼接跳跃连接
        x = self.conv1(x) # 卷积

        # 解码阶段 2
        x = self.up2(x)
        x = F.interpolate(x, size=x3.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x3], dim=1)
        x = self.conv2(x)

        # 解码阶段 3
        x = self.up3(x)
        x = F.interpolate(x, size=x2.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x2], dim=1)
        x = self.conv3(x)

        # 解码阶段 4
        x = self.up4(x)
        x = F.interpolate(x, size=x1.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x1], dim=1)
        x = self.conv4(x)

        return x