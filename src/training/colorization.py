# Task 2.1: train / evaluate the U-Net colorizer
import time
from pathlib import Path

import mlflow
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data.color import merge_lab, split_lab
from src.data.loaders import build_colorization_loaders
from src.evaluation.metrics import mae, psnr
from src.models.colorization import UNetColorizer
from src.models.factory import build_encoder, encoder_from_cfg
from src.training.regularization import EarlyStopping, warmup_cosine
from src.training.trainer import CHECKPOINT_DIR, get_device, set_seed
from src.visualization.training_plots import plot_curves


def colorization_loss(pred_ab, true_ab):
    """Smooth L1 on the scaled a/b channels. L1-type losses are less
    'averaging' than MSE, which reduces the typical washed-out sepia look."""
    return F.smooth_l1_loss(pred_ab, true_ab, beta=0.05)


def build_optimizer(model, cfg):
    """Decoder at `lr`, encoder at the smaller `encoder_lr`. Every parameter is
    registered even while frozen: AdamW skips parameters without gradients, so
    unfreezing later is just a requires_grad switch."""
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    dec = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    return torch.optim.AdamW([{"params": dec, "lr": cfg["lr"]},
                              {"params": enc, "lr": cfg.get("encoder_lr", cfg["lr"])}],
                             weight_decay=cfg.get("weight_decay", 1e-4))


def set_encoder_trainable(model, trainable, frozen_stages=0):
    for i, stage in enumerate(model.encoder.blocks):
        for p in stage.parameters():
            p.requires_grad = trainable and i >= frozen_stages


def run_epoch(model, loader, device, optimizer=None, scaler=None, scheduler=None,
              limit_batches=None):
    """Returns {'loss', 'psnr', 'mae', 'psnr_gray'} averaged over images.

    psnr_gray is the score of the trivial 'leave it gray' answer (a/b = 0),
    the baseline any useful colorizer must beat.
    """
    training = optimizer is not None
    model.train(training)
    use_amp = device.type == "cuda"
    sums, n = {"loss": 0.0, "psnr": 0.0, "mae": 0.0, "psnr_gray": 0.0}, 0
    with torch.set_grad_enabled(training):
        for i, rgb in enumerate(tqdm(loader, leave=False, desc="train" if training else "eval")):
            if limit_batches and i >= limit_batches:
                break
            rgb = rgb.to(device, non_blocking=True)
            L, ab = split_lab(rgb)
            with torch.autocast(device.type, enabled=use_amp):
                pred = model(L)
            loss = colorization_loss(pred.float(), ab)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
            with torch.no_grad():
                out = merge_lab(L, pred.float())
                gray = merge_lab(L, torch.zeros_like(ab))
                sums["loss"] += loss.item() * len(rgb)
                sums["psnr"] += psnr(out, rgb).sum().item()
                sums["mae"] += mae(out, rgb).sum().item()
                sums["psnr_gray"] += psnr(gray, rgb).sum().item()
            n += len(rgb)
    return {k: v / max(n, 1) for k, v in sums.items()}


def train_colorizer(cfg, run_name=None):
    set_seed(cfg.get("seed", 42))
    device = get_device()
    loaders = build_colorization_loaders(cfg["image_size"], cfg["batch_size"],
                                         cfg.get("num_workers", 2), cfg.get("seed", 42))
    encoder, enc_cfg = encoder_from_cfg(cfg)
    model = UNetColorizer(encoder, cfg.get("max_width", 256), cfg.get("dropout", 0.1)).to(device)
    frozen_stages = cfg.get("freeze_stages", 0)
    # Phase 1: decoder only, so its random weights don't wreck the encoder.
    warm = cfg.get("freeze_encoder_epochs", 0)
    set_encoder_trainable(model, warm == 0, frozen_stages)

    limit = cfg.get("limit_batches")
    steps = min(len(loaders["train"]), limit or len(loaders["train"]))
    optimizer = build_optimizer(model, cfg)
    scheduler = warmup_cosine(optimizer, cfg["epochs"] * steps, cfg.get("warmup_epochs", 0) * steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    stopper = EarlyStopping(cfg.get("early_stopping_patience"))

    run_name = run_name or f"color_{enc_cfg['model']}_{time.strftime('%Y%m%d_%H%M%S')}"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"{run_name}.pt"
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best = -1.0

    mlflow.set_experiment(cfg.get("experiment", "colorization"))
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: v for k, v in cfg.items() if k not in ("limit_batches", "encoder")})
        mlflow.log_params({"encoder_model": enc_cfg["model"], "device": device.type,
                           "num_params": sum(p.numel() for p in model.parameters())})
        for epoch in range(1, cfg["epochs"] + 1):
            if warm and epoch == warm + 1:
                set_encoder_trainable(model, True, frozen_stages)
                print("encoder unfrozen")
            start = time.time()
            tr = run_epoch(model, loaders["train"], device, optimizer, scaler, scheduler, limit)
            va = run_epoch(model, loaders["val"], device, limit_batches=limit)
            history["train_loss"].append(tr["loss"])
            history["val_loss"].append(va["loss"])
            history["train_acc"].append(tr["psnr"])
            history["val_acc"].append(va["psnr"])
            mlflow.log_metrics({**{f"train_{k}": v for k, v in tr.items()},
                                **{f"val_{k}": v for k, v in va.items()}}, step=epoch)
            improved = va["psnr"] > best
            if improved:
                best = va["psnr"]
                torch.save({"task": "colorization", "cfg": cfg, "enc_cfg": enc_cfg,
                            "epoch": epoch, "val_psnr": best,
                            "state_dict": model.state_dict()}, ckpt_path)
            print(f"epoch {epoch:3d}/{cfg['epochs']}  train loss {tr['loss']:.4f} "
                  f"psnr {tr['psnr']:.2f}  |  val loss {va['loss']:.4f} psnr {va['psnr']:.2f} "
                  f"mae {va['mae']:.2f} (gray {va['psnr_gray']:.2f})  "
                  f"({time.time() - start:.0f}s){'  *best' if improved else ''}")
            if stopper.step(va["psnr"]):
                print(f"early stopping: no improvement for {stopper.patience} epochs")
                break

        curves = plot_curves(history, Path("outputs/plots") / f"{run_name}_curves.png",
                             metric="PSNR (dB)")
        mlflow.log_metric("best_val_psnr", best)
        mlflow.log_artifact(str(curves))
        if cfg.get("log_checkpoint", True):
            mlflow.log_artifact(str(ckpt_path))
        samples = plot_colorization_samples(ckpt_path, "val", n=8)
        mlflow.log_artifact(str(samples))
    print(f"best val PSNR {best:.2f} dB -> {ckpt_path}")
    return ckpt_path, best


def load_colorizer(path, device=None):
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    model = UNetColorizer(build_encoder({**ckpt["enc_cfg"], "pretrained": False}),
                          cfg.get("max_width", 256), cfg.get("dropout", 0.1))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


def evaluate_colorizer(ckpt_path, split="test", limit_batches=None):
    device = get_device()
    model, cfg = load_colorizer(ckpt_path, device)
    loaders = build_colorization_loaders(cfg["image_size"], cfg["batch_size"],
                                         cfg.get("num_workers", 2))
    m = run_epoch(model, loaders[split], device, limit_batches=limit_batches)
    return {f"{split}_{k}": v for k, v in m.items()}


@torch.no_grad()
def colorize_image(model, img, image_size):
    """PIL image (colour or gray) -> (gray PIL, colorized PIL) at its own size.

    The model runs at `image_size`; the predicted a/b are upsampled and joined
    to the full-resolution L channel, so the output keeps every original detail.
    """
    from torchvision.transforms.functional import resize, to_pil_image, to_tensor

    device = next(model.parameters()).device
    rgb = to_tensor(img.convert("RGB")).unsqueeze(0).to(device)
    L, _ = split_lab(rgb)
    small = resize(L, [image_size, image_size], antialias=True)
    ab = F.interpolate(model(small), size=L.shape[-2:], mode="bilinear", align_corners=False)
    out = merge_lab(L, ab)[0].cpu()
    gray = merge_lab(L, torch.zeros_like(ab))[0].cpu()
    return to_pil_image(gray), to_pil_image(out)


def plot_colorization_samples(ckpt_path, split="val", n=8, seed=0):
    """Rows: grayscale input / model output / ground truth."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device()
    model, cfg = load_colorizer(ckpt_path, device)
    ds = build_colorization_loaders(cfg["image_size"], 1, 0)[split].dataset
    picks = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n]
    rgb = torch.stack([ds[int(i)] for i in picks]).to(device)
    L, _ = split_lab(rgb)
    with torch.no_grad():
        pred = merge_lab(L, model(L))
    gray = merge_lab(L, torch.zeros_like(pred[:, :2]))
    scores = psnr(pred, rgb)
    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 7), squeeze=False)
    for j in range(n):
        for r, (img, title) in enumerate([(gray, "input (gray)"),
                                          (pred, f"output {scores[j]:.1f} dB"),
                                          (rgb, "ground truth")]):
            axes[r, j].imshow(img[j].permute(1, 2, 0).cpu().numpy())
            axes[r, j].set_title(title, fontsize=8)
            axes[r, j].axis("off")
    plt.tight_layout()
    out = Path("outputs/colorization") / f"{Path(ckpt_path).stem}_{split}_samples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=130)
    plt.close()
    return out
