# Architecture diagrams of the report (report/figures/arch_*.png).
# Run from the project root:  python report/make_diagrams.py
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = Path("report/figures")
INK, MUTED = "#191919", "#666666"
ENC, DEC, IO = "#cce3fd", "#fde0cf", "#efefef"  # encoder / trained for the task / data


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(-0.05, w + 0.05), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", color=ENC):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=color, ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center",
            fontsize=8.5, color=INK, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.15, sub, ha="center", va="center", fontsize=7.3, color=MUTED)


def arrow(ax, a, b, text="", dashed=False, offset=0.1):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1,
                                                    ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + offset, text, ha="center", va="bottom",
                fontsize=7.3, color=MUTED)


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"saved {FIG / name}")


def overview():
    fig, ax = canvas(9, 3.5)
    box(ax, 0.1, 1.4, 1.3, 0.7, "Bird photo", "RGB or gray", IO)
    box(ax, 2.2, 1.4, 1.9, 0.7, "Shared encoder", "trained in Task 1")
    heads = [(2.6, "Pooling + linear", "fine-tuned together", "Species (200)"),
             (1.4, "U-Net decoder", "encoder at 10x lower lr", "Colours (a/b)"),
             (0.2, "Transformer decoder", "encoder frozen", "Caption")]
    arrow(ax, (1.4, 1.75), (2.2, 1.75))
    for y, title, sub, out in heads:
        box(ax, 5.0, y, 1.9, 0.7, title, sub, DEC)
        box(ax, 7.5, y, 1.4, 0.7, out, "", IO)
        arrow(ax, (4.1, 1.75), (5.0, y + 0.35))
        arrow(ax, (6.9, y + 0.35), (7.5, y + 0.35))
    save(fig, "arch_overview.png")


def scratch():
    fig, ax = canvas(9.6, 1.6)
    box(ax, 0, 0.4, 0.95, 0.8, "Image", "3 x 128²", IO)
    x = 1.15
    for i, (c, s) in enumerate([(32, 64), (64, 32), (128, 16), (256, 8), (512, 4)], 1):
        box(ax, x, 0.4, 1.0, 0.8, f"Block {i}", f"{c} x {s}²")
        arrow(ax, (x - 0.2, 0.8), (x, 0.8))
        x += 1.2
    box(ax, x, 0.4, 0.95, 0.8, "Avg pool", "512", DEC)
    arrow(ax, (x - 0.2, 0.8), (x, 0.8))
    box(ax, x + 1.15, 0.4, 1.0, 0.8, "Linear", "200 classes", DEC)
    arrow(ax, (x + 0.95, 0.8), (x + 1.15, 0.8))
    ax.text(1.15, 0.12, "Block = [3x3 conv, batch norm, ReLU] x 2, then 2x2 max pooling",
            fontsize=7.8, color=MUTED)
    save(fig, "arch_scratch.png")


def unet():
    """RegNet version: shapes at 224 px input."""
    fig, ax = canvas(9, 6.2)
    enc = [("Stem", "32 x 112²"), ("Stage 1", "224 x 56²"), ("Stage 2", "448 x 28²"),
           ("Stage 3", "1232 x 14²"), ("Stage 4", "3024 x 7²")]
    dec = [("Up 4", "32 x 112²"), ("Up 3", "224 x 56²"), ("Up 2", "256 x 28²"), ("Up 1", "256 x 14²")]
    box(ax, 0.3, 5.4, 1.8, 0.6, "L channel", "1 x 224², gray photo", IO)
    for i, (t, s) in enumerate(enc):
        y = 4.4 - i
        box(ax, 0.3, y, 1.8, 0.6, t, s)
        arrow(ax, (1.2, y + 1.0), (1.2, y + 0.6))
        if i < 4:
            box(ax, 5.0, y, 1.8, 0.6, *dec[i], DEC)
            arrow(ax, (2.1, y + 0.3), (5.0, y + 0.3), "skip (concatenate)", dashed=True, offset=0.03)
    box(ax, 5.0, 0.4, 1.8, 0.6, "Bottleneck", "256 x 7²", DEC)
    arrow(ax, (2.1, 0.7), (5.0, 0.7), "1x1 conv", offset=0.03)
    for y in (1.0, 2.0, 3.0, 4.0):
        arrow(ax, (5.9, y), (5.9, y + 0.4))
    box(ax, 5.0, 5.4, 1.8, 0.6, "Final convs, tanh", "2 x 224² (a/b)", DEC)
    arrow(ax, (5.9, 5.0), (5.9, 5.4))
    arrow(ax, (2.1, 5.7), (5.0, 5.7), "skip: full-resolution L", dashed=True, offset=0.03)
    box(ax, 7.3, 5.4, 1.5, 0.6, "Colour photo", "L + predicted a/b", IO)
    arrow(ax, (6.8, 5.7), (7.3, 5.7))
    ax.text(1.2, 0.15, "Encoder from Task 1", ha="center", fontsize=8, color=MUTED)
    ax.text(5.9, 0.15, "Decoder, trained from scratch", ha="center", fontsize=8, color=MUTED)
    save(fig, "arch_unet.png")


def captioner():
    fig, ax = canvas(9.4, 3.3)
    box(ax, 0, 2.2, 1.2, 0.8, "Image", "3 x 224²", IO)
    box(ax, 1.6, 2.2, 1.6, 0.8, "Frozen encoder", "3024 x 7 x 7")
    box(ax, 3.6, 2.2, 1.9, 0.8, "49 visual tokens", "linear to 512 + position", DEC)
    box(ax, 0, 0.5, 1.8, 0.8, "Words so far", "<start> this bird has", IO)
    box(ax, 2.2, 0.5, 1.6, 0.8, "Embedding", "512 + position", DEC)
    ax.add_patch(FancyBboxPatch((4.2, 0.1), 3.3, 1.6, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="#ffffff", ec=INK, lw=0.8))
    for x, t, s in ((4.3, "Masked\nself-att.", ""), (5.38, "Cross-\nattention", ""), (6.46, "Feed-\nforward", "")):
        box(ax, x, 0.45, 0.95, 0.75, t, s, DEC)
    arrow(ax, (5.25, 0.82), (5.38, 0.82))
    arrow(ax, (6.33, 0.82), (6.46, 0.82))
    ax.text(5.85, 1.45, "Transformer decoder, 3 layers, 8 heads", ha="center", fontsize=7.8, color=MUTED)
    box(ax, 7.9, 0.5, 1.4, 0.8, "Next word", "softmax, 1,127", IO)
    arrow(ax, (1.2, 2.6), (1.6, 2.6))
    arrow(ax, (3.2, 2.6), (3.6, 2.6))
    arrow(ax, (1.8, 0.9), (2.2, 0.9))
    arrow(ax, (3.8, 0.9), (4.2, 0.9))
    arrow(ax, (7.5, 0.9), (7.9, 0.9))
    ax.plot([5.5, 5.85], [2.6, 2.6], color=INK, lw=1)
    arrow(ax, (5.85, 2.6), (5.85, 1.7))
    ax.text(5.95, 2.1, "keys and values", fontsize=7.3, color=MUTED, va="center")
    save(fig, "arch_captioner.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    overview()
    scratch()
    unet()
    captioner()
