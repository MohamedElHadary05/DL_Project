# U-Net colorizer: the classification encoder + a light decoder with skip connections
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD


def conv_bn_relu(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    """Upsample to the skip's resolution, concatenate the skip, two 3x3 convs."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(conv_bn_relu(c_in + c_skip, c_out), conv_bn_relu(c_out, c_out))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNetColorizer(nn.Module):
    """Grayscale L channel -> predicted a/b channels (scaled to [-1, 1]).

    The encoder (any encoder from src/models/factory.py, usually the one
    trained for classification) sees the gray image replicated to 3 channels
    and normalized like ImageNet, i.e. the input it was trained on. The
    decoder climbs back up through every encoder stage (skip connections keep
    the edges sharp) and a final full-resolution skip from the L channel.
    """

    def __init__(self, encoder, max_width=256, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        chans = encoder.stage_channels
        c = min(max_width, chans[-1])
        self.bottleneck = nn.Sequential(nn.Conv2d(chans[-1], c, 1, bias=False),
                                        nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                                        nn.Dropout2d(dropout))
        ups = []
        for skip in reversed(chans[:-1]):
            out = max(32, min(max_width, skip))
            ups.append(UpBlock(c, skip, out))
            c = out
        self.ups = nn.ModuleList(ups)
        self.final = nn.Sequential(conv_bn_relu(c + 1, 32), nn.Conv2d(32, 2, 1))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, L):
        """L: (B, 1, H, W) in [0, 100]. Returns ab / AB_SCALE, (B, 2, H, W)."""
        gray = (L / 100).expand(-1, 3, -1, -1)
        feats = self.encoder.forward_stages((gray - self.mean) / self.std)
        x = self.bottleneck(feats[-1])
        for up, skip in zip(self.ups, reversed(feats[:-1])):
            x = up(x, skip)
        x = F.interpolate(x, size=L.shape[-2:], mode="bilinear", align_corners=False)
        return torch.tanh(self.final(torch.cat([x, L / 50 - 1], 1)))
