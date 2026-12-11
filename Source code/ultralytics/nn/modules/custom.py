import torch
import torch.nn as nn

class CBL(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Resblock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
        self.block = nn.Sequential(
            CBL(in_channels, in_channels, kernel_size=1),
            CBL(in_channels, out_channels, kernel_size=3))
    def forward(self, x):
        return self.conv(x) + self.block(x)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avgout, maxout], dim=1)
        return self.sigmoid(self.conv(attention)) * x

class Parallel_conv(nn.Module):
    def __init__(self, in_channels):
        super(Parallel_conv, self).    __init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(8, in_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.conv1 = nn.Conv2d(in_channels, in_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.conv3 = nn.Conv2d(in_channels, in_channels, 5, padding=2, groups=in_channels, bias=False)
    def forward(self, x):
        x = self.encoder(x)
        return torch.cat([self.conv1(x), self.conv2(x), self.conv3(x)], dim=1)

class SA_double_attention(nn.Module):
    def __init__(self, in_channels=8):
        super().__init__()
        self.parallel_conv = Parallel_conv(in_channels)
        self.attention = SpatialAttention(3)
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels, 3, 3, padding=1, bias=False)
        )
    def forward(self, x):
        x = self.parallel_conv(x)
        return self.decoder(self.attention(x))

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=8):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y

class CA(nn.Module):
    def __init__(self, in_channels=8):
        super().__init__()
        self.conv_in = nn.Conv2d(3, in_channels, 3, padding=1, bias=False)
        self.se_block = SEBlock(channel=in_channels)
        self.conv_out = nn.Conv2d(in_channels, 3, 3, padding=1, bias=False)
    def forward(self, x):
        return x + self.conv_out(self.se_block(self.conv_in(x)))

class SCALE(nn.Module):
    def __init__(self):
        super(SCALE, self).__init__()
        self.sa = SA_double_attention(in_channels=8)
        self.ca = CA(in_channels=8)
    def forward(self, x):
        return self.sa(x) + self.ca(x)


class ParallelConvFull(nn.Module):
    """Original research-paper parallel multi-scale convolution branch (in_channels=32)."""

    def __init__(self, in_channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(16, in_channels, 3, padding=1),
            nn.LeakyReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2)

    def forward(self, x):
        x = self.encoder(x)
        return torch.cat([self.conv1(x), self.conv2(x), self.conv3(x)], dim=1)


class SADoubleAttentionFull(nn.Module):
    """Original research-paper dual spatial attention branch (3x3 and 5x5)."""

    def __init__(self, in_channels: int = 32):
        super().__init__()
        self.parallel_conv = ParallelConvFull(in_channels)
        self.attention1 = nn.Sequential(SpatialAttention(3))
        self.attention2 = nn.Sequential(SpatialAttention(5))
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels * 6, in_channels * 3, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels * 3, in_channels, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels, 3, 3, padding=1),
        )

    def forward(self, x):
        x = self.parallel_conv(x)
        cat_attention = torch.cat([self.attention1(x), self.attention2(x)], dim=1)
        return self.decoder(cat_attention)


class SEBlockFull(nn.Module):
    """Squeeze-and-Excitation block with reduction=16 matching SCALE.py."""

    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class CAFull(nn.Module):
    """Original research-paper channel attention branch with Resblocks and SEBlock."""

    def __init__(self, in_channels: int = 32):
        super().__init__()
        self.res1 = Resblock(3, in_channels)
        self.se_block = SEBlockFull(channel=in_channels, reduction=16)
        self.res2 = Resblock(in_channels, 3)

    def forward(self, x):
        return self.res2(self.se_block(self.res1(x)))


class SCALEFull(nn.Module):
    """Original research-paper SCALE module (PArallel_Attention_double_SA, in_channels=32)."""

    def __init__(self, in_channels: int = 32):
        super().__init__()
        self.sa = SADoubleAttentionFull(in_channels=in_channels)
        self.ca = CAFull(in_channels=in_channels)

    def forward(self, x):
        return self.sa(x) + self.ca(x)