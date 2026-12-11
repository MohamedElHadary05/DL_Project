# generic training / validation loop + MLflow logging
import copy
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.loaders import build_classification_loaders
from src.data.transforms import get_eval_transform, get_tta_views
from src.evaluation.metrics import classification_metrics, top_k_accuracy
from src.models.factory import build_model
from src.training.regularization import BatchMixer, EarlyStopping, make_ema, warmup_cosine
from src.visualization.training_plots import plot_curves

CHECKPOINT_DIR = Path("outputs/checkpoints")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_optimizer(model, cfg):
    """AdamW with two groups: the new head uses `lr`, the encoder `encoder_lr`.

    Fine-tuning a pretrained encoder with a smaller lr keeps it from forgetting
    its ImageNet features; frozen parameters are left out entirely. Norm layers
    and biases get no weight decay (decaying them only hurts).
    """
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "encoder" if name.startswith("encoder.") else "head"
        decay = p.ndim > 1
        groups.setdefault((part, decay), []).append(p)
    wd = cfg.get("weight_decay", 0.0)
    lrs = {"head": cfg["lr"], "encoder": cfg.get("encoder_lr", cfg["lr"])}
    param_groups = [{"params": ps, "lr": lrs[part], "weight_decay": wd if decay else 0.0}
                    for (part, decay), ps in groups.items()]
    return torch.optim.AdamW(param_groups, lr=cfg["lr"])


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
              limit_batches=None, scheduler=None, mixer=None, ema=None, clip_grad=None,
              tta=False):
    """One pass over `loader`. Trains if an optimizer is given, else evaluates.

    Returns (mean loss, metrics dict, all logits, all labels). Training metrics
    are measured on the augmented / mixed batches, so they understate how well
    the model fits the clean training images (see clean_train_accuracy).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, all_logits, all_labels = 0.0, [], []
    use_amp = device.type == "cuda"

    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(tqdm(loader, leave=False,
                                        desc="train" if training else "eval")):
            if limit_batches and i >= limit_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            target = y
            if training and mixer is not None and mixer.enabled:
                x, target = mixer(x, y)
            with torch.autocast(device.type, enabled=use_amp):
                if tta:  # average the softmax over the original and mirrored image
                    logits = torch.stack([model(v).float().log_softmax(1)
                                          for v in get_tta_views(x)]).exp().mean(0).log()
                else:
                    logits = model(x)
                loss = criterion(logits, target)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if clip_grad:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
                if ema is not None:
                    ema.update_parameters(model)
            total_loss += loss.item() * len(y)
            all_logits.append(logits.detach().float().cpu())
            all_labels.append(y.cpu())

    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    metrics = classification_metrics(labels.numpy(), logits.argmax(1).numpy())
    metrics["top5_accuracy"] = top_k_accuracy(logits, labels, k=5)
    return total_loss / len(labels), metrics, logits, labels


def clean_train_accuracy(model, train_loader, device, cfg, limit_batches=None):
    """Accuracy on the training images WITHOUT augmentation.

    This is the number to compare with val accuracy when measuring
    overfitting: the train accuracy logged during training is on augmented,
    mixed images and is always lower.
    """
    ds = copy.copy(train_loader.dataset)
    ds.transform = get_eval_transform(cfg["image_size"])
    loader = DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg.get("num_workers", 2))
    _, metrics, _, _ = run_epoch(model, loader, nn.CrossEntropyLoss(), device,
                                 limit_batches=limit_batches)
    return metrics["accuracy"]


def train_classifier(cfg, run_name=None):
    """Train the model described by `cfg`; best val checkpoint goes to outputs/."""
    set_seed(cfg.get("seed", 42))
    device = get_device()
    train_loader, val_loader, _, class_names = build_classification_loaders(
        image_size=cfg["image_size"], batch_size=cfg["batch_size"],
        num_workers=cfg.get("num_workers", 2), seed=cfg.get("seed", 42),
        augmentation=cfg.get("augmentation", "light"),
    )
    model = build_model(cfg, len(class_names)).to(device)
    if cfg.get("channels_last") and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    optimizer = build_optimizer(model, cfg)
    limit = cfg.get("limit_batches")
    steps_per_epoch = min(len(train_loader), limit or len(train_loader))
    scheduler = warmup_cosine(optimizer, cfg["epochs"] * steps_per_epoch,
                              cfg.get("warmup_epochs", 0) * steps_per_epoch)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    mixer = BatchMixer.from_cfg(cfg, len(class_names))
    ema = make_ema(model, cfg.get("ema_decay"))
    stopper = EarlyStopping(cfg.get("early_stopping_patience"))

    run_name = run_name or f"{cfg['model']}_{time.strftime('%Y%m%d_%H%M%S')}"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"{run_name}.pt"
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_epoch = -1.0, 0

    mlflow.set_experiment(cfg.get("experiment", "classification"))
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: v for k, v in cfg.items() if k != "limit_batches"})
        mlflow.log_params({
            "device": device.type,
            "num_params": sum(p.numel() for p in model.parameters()),
            "num_trainable_params": sum(p.numel() for p in model.parameters()
                                        if p.requires_grad),
        })

        for epoch in range(1, cfg["epochs"] + 1):
            start = time.time()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_m, _, _ = run_epoch(
                model, train_loader, criterion, device, optimizer, scaler, limit,
                scheduler=scheduler, mixer=mixer, ema=ema, clip_grad=cfg.get("clip_grad"))
            # Validate the EMA weights when EMA is on: those are the ones we keep.
            eval_model = ema.module if ema is not None else model
            val_loss, val_m, _, _ = run_epoch(eval_model, val_loader, nn.CrossEntropyLoss(),
                                              device, limit_batches=limit)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_m["accuracy"])
            history["val_acc"].append(val_m["accuracy"])
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss, "lr": lr,
                                **{f"train_{k}": v for k, v in train_m.items()},
                                **{f"val_{k}": v for k, v in val_m.items()}}, step=epoch)

            improved = val_m["accuracy"] > best_acc
            if improved:
                best_acc, best_epoch = val_m["accuracy"], epoch
                torch.save({"cfg": cfg, "class_names": class_names, "epoch": epoch,
                            "val_accuracy": best_acc,
                            "state_dict": eval_model.state_dict()}, ckpt_path)
            print(f"epoch {epoch:3d}/{cfg['epochs']}  "
                  f"train loss {train_loss:.3f} acc {train_m['accuracy']:.3f}  |  "
                  f"val loss {val_loss:.3f} acc {val_m['accuracy']:.3f} "
                  f"f1 {val_m['f1_macro']:.3f}  ({time.time() - start:.0f}s)"
                  f"{'  *best' if improved else ''}")
            if stopper.step(val_m["accuracy"]):
                print(f"early stopping: no improvement for {stopper.patience} epochs")
                break

        # Overfitting check on the best weights: clean train acc vs val acc.
        best_model, _, _ = load_checkpoint(ckpt_path, device)
        train_clean = clean_train_accuracy(best_model, train_loader, device, cfg, limit)
        gap = train_clean - best_acc
        print(f"best epoch {best_epoch}: clean train acc {train_clean:.3f}, "
              f"val acc {best_acc:.3f}, generalization gap {gap:.3f}")

        curves = plot_curves(history, Path("outputs/plots") / f"{run_name}_curves.png")
        mlflow.log_metrics({"best_val_accuracy": best_acc, "best_epoch": best_epoch,
                            "train_clean_accuracy": train_clean, "generalization_gap": gap})
        mlflow.log_artifact(str(curves))
        if cfg.get("log_checkpoint", True):  # tuning trials skip the extra copy
            mlflow.log_artifact(str(ckpt_path))

    print(f"best val accuracy {best_acc:.3f} -> {ckpt_path}")
    return ckpt_path, best_acc


def load_checkpoint(path, device=None):
    """Rebuild the model from a checkpoint. Returns (model, cfg, class_names)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # The checkpoint holds every weight: skip the ImageNet download.
    model = build_model({**ckpt["cfg"], "pretrained": False},
                        len(ckpt["class_names"])).to(device)
    state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()
             if k != "n_averaged"}  # EMA (AveragedModel) checkpoints
    model.load_state_dict(state)
    model.eval()
    return model, ckpt["cfg"], ckpt["class_names"]


def evaluate_classifier(ckpt_paths, limit_batches=None, tta=False):
    """Final test-set evaluation. Run this once per final model, not for tuning.

    With several checkpoints, their softmax outputs are averaged (ensemble).
    """
    if isinstance(ckpt_paths, (str, Path)):
        ckpt_paths = [ckpt_paths]
    device = get_device()
    probs, labels = 0, None
    for path in ckpt_paths:
        model, cfg, class_names = load_checkpoint(path, device)
        _, _, test_loader, _ = build_classification_loaders(
            image_size=cfg["image_size"], batch_size=cfg["batch_size"],
            num_workers=cfg.get("num_workers", 2),
        )
        _, _, logits, labels = run_epoch(model, test_loader, nn.CrossEntropyLoss(), device,
                                         limit_batches=limit_batches, tta=tta)
        probs = probs + logits.softmax(1) / len(ckpt_paths)
    log_probs = probs.clamp_min(1e-12).log()
    loss = nn.functional.nll_loss(log_probs, labels).item()
    metrics = classification_metrics(labels.numpy(), probs.argmax(1).numpy())
    metrics["top5_accuracy"] = top_k_accuracy(probs, labels, k=5)
    return {"test_loss": loss, **{f"test_{k}": v for k, v in metrics.items()}}, \
        probs.argmax(1).numpy(), labels.numpy(), class_names
