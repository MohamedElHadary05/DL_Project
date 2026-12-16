# RGB <-> CIE Lab in torch (sRGB, D65 white), so it runs on the GPU in batches
#
# Colorization works in Lab: L (lightness) is exactly the grayscale input,
# a/b hold all the colour. The model only predicts a/b, so it can never
# change the structure of the image, and the loss ignores brightness.
import torch

_RGB2XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                         [0.212671, 0.715160, 0.072169],
                         [0.019334, 0.119193, 0.950227]])
_WHITE = torch.tensor([0.950456, 1.0, 1.088754])
_EPS = 0.008856  # (6/29)^3
AB_SCALE = 110.0  # |a|, |b| stay below ~110 for real photos -> targets in [-1, 1]


def _per_pixel(m, x):
    """Apply a 3x3 matrix to the channel dimension of a (B, 3, H, W) tensor."""
    return torch.einsum("ij,bjhw->bihw", m.to(x), x)


def rgb_to_lab(rgb):
    """rgb in [0, 1], (B, 3, H, W) -> Lab with L in [0, 100]."""
    rgb = rgb.clamp(0, 1)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = _per_pixel(_RGB2XYZ, lin) / _WHITE.to(rgb).view(1, 3, 1, 1)
    f = torch.where(xyz > _EPS, xyz.clamp_min(1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], 1)


def lab_to_rgb(lab):
    """Inverse of rgb_to_lab; output clamped to [0, 1]."""
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (L + 16) / 116
    f = torch.stack([fy + a / 500, fy, fy - b / 200], 1)
    xyz = torch.where(f ** 3 > _EPS, f ** 3, (f - 16 / 116) / 7.787)
    xyz = xyz * _WHITE.to(lab).view(1, 3, 1, 1)
    lin = _per_pixel(torch.linalg.inv(_RGB2XYZ), xyz).clamp(0, 1)
    rgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp_min(1e-12) ** (1 / 2.4) - 0.055)
    return rgb.clamp(0, 1)


def split_lab(rgb):
    """rgb [0, 1] -> (L in [0, 100] as (B, 1, H, W), ab / AB_SCALE as (B, 2, H, W))."""
    lab = rgb_to_lab(rgb)
    return lab[:, :1], lab[:, 1:] / AB_SCALE


def merge_lab(L, ab_scaled):
    """Inverse of split_lab: L (B, 1, H, W) + predicted scaled ab -> rgb [0, 1]."""
    return lab_to_rgb(torch.cat([L, ab_scaled * AB_SCALE], 1))
