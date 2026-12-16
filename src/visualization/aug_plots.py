from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data.dataset import load_cub
from src.data.transforms import get_eval_transform, get_train_transform

OUT = Path("outputs/eda")
ROWS = [0, 1500, 3000, 4500]


def unnormalize(t):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_policy(train, policy, size, path, n_aug=5):
    """Original image, then `n_aug` random draws of one augmentation policy."""
    tf = get_train_transform(size, policy)
    fig, axes = plt.subplots(len(ROWS), n_aug + 1, figsize=(2.2 * (n_aug + 1), 2.3 * len(ROWS)))
    for r, idx in enumerate(ROWS):
        img = train[idx]["image"].convert("RGB")
        axes[r, 0].imshow(img)
        axes[r, 0].set_title("original", fontsize=8)
        for c in range(1, n_aug + 1):
            axes[r, c].imshow(unnormalize(tf(img)))
            axes[r, c].set_title(f"{policy} aug {c}", fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_mixing(train, size, path):
    """Two source images, their MixUp and their CutMix (with mixed label weights)."""
    from torchvision.transforms import v2

    tf = get_eval_transform(size)
    a, b = (train[i] for i in (0, 3000))
    x = torch.stack([tf(a["image"].convert("RGB")), tf(b["image"].convert("RGB"))])
    y = torch.tensor([0, 1])
    torch.manual_seed(3)
    panels = [("image A", x[0]), ("image B", x[1])]
    for name, op in [("MixUp", v2.MixUp(alpha=0.8, num_classes=2)),
                     ("CutMix", v2.CutMix(alpha=1.0, num_classes=2))]:
        xm, ym = op(x, y)
        panels.append((f"{name}  A {ym[0, 0]:.2f} / B {ym[0, 1]:.2f}", xm[0]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.3))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(unnormalize(img))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, _ = load_cub()
    print("saved", plot_policy(train, "light", 128, OUT / "augmentation_examples.png", 4))
    print("saved", plot_policy(train, "heavy", 224, OUT / "augmentation_heavy.png"))
    print("saved", plot_mixing(train, 224, OUT / "mixup_cutmix.png"))


if __name__ == "__main__":
    main()
