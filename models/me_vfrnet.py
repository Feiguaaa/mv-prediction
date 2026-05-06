import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Basic Convolution Block
# -----------------------------
def conv_block(in_ch, out_ch, kernel=3, stride=1, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )

# -----------------------------
# MV Embedding Network
# -----------------------------
class MVEncoder(nn.Module):
    def __init__(self, in_channels=2, out_channels=64):
        super(MVEncoder, self).__init__()
        self.encoder = nn.Sequential(
            conv_block(in_channels, 32),
            conv_block(32, out_channels)
        )

    def forward(self, mv_seq):
        #B, N, C, H, W = mv_seq.shape
        B, C, H, W = mv_seq.shape
        #mv = mv_seq[:, -1]
        feat = self.encoder(mv_seq)
        #mv_seq = mv_seq.contiguous().view(B * N, C, H, W)
        #feat = self.encoder(mv_seq)
        #feat = feat.view(B, N, -1, H, W)
        return feat

# -----------------------------
# Image Feature Extractor (Shared)
# -----------------------------
class ImageEncoder(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super(ImageEncoder, self).__init__()
        self.encoder = nn.Sequential(
            conv_block(in_channels, 32),
            conv_block(32, out_channels)
        )

    def forward(self, img_seq):
        #B, N, C, H, W = img_seq.shape
        B, C, H, W = img_seq.shape
        #img = img_seq[:, -1]  # [B, C, H, W]
        feat = self.encoder(img_seq)
        #img_seq = img_seq.contiguous().view(B * N, C, H, W)  # 替代 view
        #feat = self.encoder(img_seq)
        #feat = feat.view(B, N, -1, H, W)
        return feat

# -----------------------------
# ConvLSTM Cell
# -----------------------------
class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super(ConvLSTMCell, self).__init__()
        padding = kernel_size // 2
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim,
                              kernel_size=kernel_size, padding=padding)

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.split(gates, self.hidden_dim, dim=1)
        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

# -----------------------------
# ConvLSTM Over Time
# -----------------------------
class ConvLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ConvLSTM, self).__init__()
        self.cell = ConvLSTMCell(input_dim, hidden_dim)

    def forward(self, x_seq):
        B, N, C, H, W = x_seq.shape
        h, c = torch.zeros(B, C, H, W).to(x_seq.device), torch.zeros(B, C, H, W).to(x_seq.device)
        for t in range(N):
            h, c = self.cell(x_seq[:, t], h, c)
        return h  # last hidden state

# -----------------------------
# Decoder (UNet-like)
# -----------------------------
class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels=3):
        super(Decoder, self).__init__()
        '''
        self.decoder = nn.Sequential(
            conv_block(in_channels, 64),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            conv_block(64, 32),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            conv_block(32, 16),
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1)
        )
        '''
        self.decoder = nn.Sequential(
            conv_block(in_channels, 64),
            conv_block(64, 32),
            conv_block(32, 16),
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.decoder(x)

# -----------------------------
# Overall Network
# -----------------------------
class ME_VFRNet(nn.Module):
    def __init__(self):
        super(ME_VFRNet, self).__init__()
        self.mv_encoder = MVEncoder()
        self.img_encoder = ImageEncoder()
        #self.conv_lstm = ConvLSTM(input_dim=128, hidden_dim=128)
        self.decoder = Decoder(in_channels=128)

    def forward(self, img_seq, mv_seq):
        img_feat = self.img_encoder(img_seq)  # [B, N, C, H, W]
        mv_feat = self.mv_encoder(mv_seq)     # [B, N, C, H, W]
        #fused = torch.cat([img_feat, mv_feat], dim=2)  # concat along channel dim
        #fused = fused.permute(0, 1, 2, 3, 4)  # [B, N, C, H, W]
        #h = self.conv_lstm(fused)  # [B, C, H, W]
        #out = self.decoder(h)
        fused = torch.cat([img_feat, mv_feat], dim=1)  # [B, 128, H, W]
        out = self.decoder(fused)
        return out
