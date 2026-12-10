import torch
import torch.nn as nn

class CBAM(nn.Module):
    """Convolutional Block Attention Module: 通道 + 空间注意力"""

    def __init__(self, c1, reduction=16):
        super().__init__()
        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, c1 // reduction, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(c1 // reduction, c1, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

        # 空间注意力
        self.conv_spatial = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False), nn.Sigmoid())

    def forward(self, x):
        # 通道注意力
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = self.sigmoid(self.conv_spatial(torch.cat([avg_out, max_out], dim=1)))
        x = x * spatial_att

        return x