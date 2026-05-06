import torch
import torch.nn as nn

class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(input_channels + hidden_channels, 4 * hidden_channels,
                              kernel_size=kernel_size, padding=padding)

    def forward(self, x, h_prev, c_prev):
        combined = torch.cat([x, h_prev], dim=1)
        conv_output = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_output, self.hidden_channels, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c


class ConvLSTMBlock(nn.Module):
    def __init__(self, input_channels, hidden_channels, output_channels):
        super().__init__()
        self.cell = ConvLSTMCell(input_channels, hidden_channels)
        #self.conv1x1 = nn.Conv2d(hidden_channels, 512, kernel_size=1)  # 统一通道为 512 解码用
        self.conv1x1 = nn.Conv2d(hidden_channels, output_channels, kernel_size=1)
    def forward(self, x_seq):  # (T, B, C, H, W)
        T, B, C, H, W = x_seq.shape
        h = torch.zeros(B, self.cell.hidden_channels, H, W, device=x_seq.device)
        c = torch.zeros_like(h)
        for t in range(T):
            h, c = self.cell(x_seq[t], h, c)
        return self.conv1x1(h)
