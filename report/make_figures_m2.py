# Milestone 2 figures for the report: training curves read from the MLflow databases
# of the Kaggle runs, resized result images, and one clean caption-sample grid.
# Needs kaggle_results/report_assets/ (report_assets.zip of notebook D, unpacked).
# Run from the project root:  python -m report.make_figures_m2
import sqlite3
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ASSETS = Path("kaggle_results/report_assets/assets")
FIG = Path("report/figures")
LOSS_RUNS = Path("report/caption_loss_epochs.csv")  # epochs of notebook E, from its log
CAPTIONS = ASSETS / "D/outputs/captioning/caption_regnet_test_captions.csv"

# One colour per encoder in every plot
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e7e7e7", "axes.axisbelow": True, "axes.titlecolor": INK, "legend.frameon": False,
})

PHOTOS = {
    "A/outputs/gradcam/convnext_tiny_448_test_correct_wrong.png": "gradcam_convnext.jpg",
    "B/outputs/gradcam/regnet_swag_test_correct_wrong.png": "gradcam_regnet.jpg",
    "D/outputs/analysis/confused_pairs.png": "confused_pairs.jpg",
    "D/outputs/analysis/colorization_models.png": "colorization_models.jpg",
}


def history(db, run, metric):
    with sqlite3.connect(ASSETS / db / "mlflow.db") as con:
        rows = con.execute("SELECT m.step, m.value FROM metrics m JOIN runs r ON r.run_uuid = m.run_uuid "
                           "WHERE r.name = ? AND m.key = ? ORDER BY m.step", (run, metric)).fetchall()
    return [s for s, _ in rows], [v for _, v in rows]


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=170)
    plt.close()


def classification_curves():
    """Training (dashed) and validation (solid) accuracy of the four Milestone 2 classifiers."""
    runs = [("B", "regnet_swag", "RegNetY-16GF", BLUE), ("A", "convnext_tiny_448", "ConvNeXt-Tiny", ORANGE),
            ("A", "resnet18_heavy", "ResNet-18", AQUA), ("A", "scratch_heavy", "Scratch CNN", YELLOW)]
    _, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for ax, (db, run, label, color) in zip(axes, runs):
        for metric, style in (("val_accuracy", "-"), ("train_accuracy", "--")):
            x, y = history(db, run, metric)
            ax.plot(x, [100 * v for v in y], style, color=color, lw=2,
                    label="validation" if style == "-" else "training (augmented)")
        ax.set_title(label)
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("accuracy (%)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    save("m2_classification_curves.png")


def colorization_curves():
    _, ax = plt.subplots(figsize=(5.2, 3.4))
    for db, run, label, color in (("D", "color_regnet", "RegNet", BLUE), ("C", "color_convnext", "ConvNeXt", ORANGE)):
        for metric, style, split in (("val_psnr", "-", "validation"), ("train_psnr", "--", "training")):
            ax.plot(*history(db, run, metric), style, color=color, lw=2, label=f"{label}, {split}")
    gray = history("D", "color_regnet", "val_psnr_gray")[1][0]
    ax.axhline(gray, color=MUTED, lw=1.2, ls=":")
    ax.text(30, gray + 0.1, "gray photo", color=MUTED, ha="right", fontsize=9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=8.5)
    save("m2_colorization_curves.png")


def captioning_curves():
    """Validation loss and BLEU-4 of the loss-selected runs; the dots mark the two kinds of checkpoint."""
    df = pd.read_csv(LOSS_RUNS)
    _, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for run, label, color in (("caption_regnet_loss", "RegNet", BLUE), ("caption_convnext_loss", "ConvNeXt", ORANGE)):
        part = df[df["run"] == run]
        if part.empty:
            continue
        for ax, col, pick in ((axes[0], "val_loss", "idxmin"), (axes[1], "val_bleu4", "idxmax")):
            ax.plot(part["epoch"], part[col], color=color, lw=2, label=label)
            best = part.loc[getattr(part[col], pick)()]
            ax.plot(best["epoch"], best[col], "o", color=color, ms=8, mec="white", mew=1.5)
    for ax, title in zip(axes, ("Validation loss: smooth", "Validation BLEU-4 (greedy): jumps")):
        ax.set_title(title)
        ax.set_xlabel("epoch")
    axes[0].legend()
    save("m2_captioning_curves.png")


def caption_samples(n=6, seed=3):
    from src.data.dataset import load_cub
    from src.data.preprocessing import clean_test_indices

    test = load_cub()[1]
    index = clean_test_indices(len(test))
    rows = pd.read_csv(CAPTIONS).sample(n, random_state=seed)
    _, axes = plt.subplots(2, 3, figsize=(10.5, 8.2))
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        img = test[index[int(row["position"])]]["image"].convert("RGB")
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        ax.imshow(img.crop((left, top, left + side, top + side)).resize((400, 400)))
        ax.axis("off")
        ax.text(0, 415, "\n".join(textwrap.wrap("Model: " + row["generated"], 38)), va="top", fontsize=9.5,
                fontweight="bold", color=INK)
        ax.text(0, 463, "\n".join(textwrap.wrap("Human: " + row["reference_1"], 46)[:4]), va="top", fontsize=9,
                color=MUTED)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.12, hspace=0.36, wspace=0.08)
    plt.savefig(FIG / "caption_samples.jpg", dpi=150)
    plt.close()


def main():
    for src, dst in PHOTOS.items():
        img = Image.open(ASSETS / src).convert("RGB")
        img.thumbnail((1500, 2200))
        img.save(FIG / dst, quality=88)
    classification_curves()
    colorization_curves()
    if LOSS_RUNS.exists():
        captioning_curves()
    caption_samples()


if __name__ == "__main__":
    main()
