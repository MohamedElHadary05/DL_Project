# Task 2.2: train / evaluate the captioner (frozen encoder + Transformer decoder)
import time
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
from tqdm import tqdm

from src.data.captions import END, PAD, START, Vocabulary, captions_for, tokenize
from src.data.dataset import load_cub
from src.data.loaders import build_caption_loaders, split_indices
from src.evaluation.metrics import caption_metrics
from src.models.captioning import CaptionModel
from src.models.factory import build_encoder, encoder_from_cfg
from src.training.regularization import EarlyStopping, warmup_cosine
from src.training.trainer import CHECKPOINT_DIR, get_device, set_seed
from src.visualization.training_plots import plot_curves


def build_vocab(cfg):
    """Vocabulary from the TRAIN split captions only (val/test words unseen)."""
    train_hf, test_hf = load_cub()
    idx = split_indices(train_hf, test_hf, seed=cfg.get("seed", 42))
    descriptions = train_hf.select(idx["train"])["description"]
    return Vocabulary.build([c for d in descriptions for c in captions_for(d)],
                            min_freq=cfg.get("min_word_freq", 5))


def make_model(cfg, encoder, vocab_size):
    return CaptionModel(encoder, vocab_size, cfg["image_size"], cfg.get("d_model", 512),
                        cfg.get("nhead", 8), cfg.get("num_layers", 3), cfg.get("dim_ff", 2048),
                        cfg.get("dropout", 0.3), cfg.get("max_len", 40), pad_idx=0)


def train_epoch(model, loader, criterion, optimizer, scaler, scheduler, device,
                limit_batches=None, clip_grad=1.0):
    model.train()
    use_amp = device.type == "cuda"
    total, count = 0.0, 0
    for i, (imgs, tokens, owner, _) in enumerate(tqdm(loader, leave=False, desc="train")):
        if limit_batches and i >= limit_batches:
            break
        imgs, tokens, owner = imgs.to(device), tokens.to(device), owner.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(imgs, tokens, owner)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        n = (tokens[:, 1:] != 0).sum().item()
        total, count = total + loss.item() * n, count + n
    return total / max(count, 1)


@torch.no_grad()
def evaluate_loader(model, loader, vocab, device, beam_size=3, limit_batches=None):
    """Teacher-forced loss + generated captions scored against all references.

    Returns (metrics dict, list of (dataset position, generated, references)).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    use_amp = device.type == "cuda"
    start, end = vocab.stoi[START], vocab.stoi[END]
    total, count, refs, hyps, rows = 0.0, 0, [], [], []
    for i, (imgs, tokens, owner, pos) in enumerate(tqdm(loader, leave=False, desc="eval")):
        if limit_batches and i >= limit_batches:
            break
        imgs, tokens, owner = imgs.to(device), tokens.to(device), owner.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(imgs, tokens, owner)
            gen = model.generate(imgs, start, end, beam_size)
        loss = criterion(logits.float().reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
        n = (tokens[:, 1:] != 0).sum().item()
        total, count = total + loss.item() * n, count + n
        for j, ids in enumerate(gen):
            ref_caps = loader.dataset.captions[int(pos[j])]
            hyp = vocab.decode(ids)
            refs.append([tokenize(c) for c in ref_caps])
            hyps.append(tokenize(hyp))
            rows.append((int(pos[j]), hyp, ref_caps))
    metrics = {"loss": total / max(count, 1), **caption_metrics(refs, hyps)}
    return metrics, rows


def train_captioner(cfg, run_name=None):
    set_seed(cfg.get("seed", 42))
    device = get_device()
    vocab = build_vocab(cfg)
    loaders = build_caption_loaders(vocab, cfg["image_size"], cfg["batch_size"],
                                    cfg.get("num_workers", 2), cfg.get("max_len", 40),
                                    cfg.get("seed", 42), cfg.get("augment", True))
    encoder, enc_cfg = encoder_from_cfg(cfg)
    model = make_model(cfg, encoder, len(vocab)).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01))
    limit = cfg.get("limit_batches")
    steps = min(len(loaders["train"]), limit or len(loaders["train"]))
    scheduler = warmup_cosine(optimizer, cfg["epochs"] * steps, cfg.get("warmup_epochs", 1) * steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi[PAD],
                                    label_smoothing=cfg.get("label_smoothing", 0.1))
    stopper = EarlyStopping(cfg.get("early_stopping_patience"))
    monitor = cfg.get("monitor", "bleu4")
    sign = -1 if monitor == "loss" else 1  # a lower loss is better, a higher BLEU is better

    run_name = run_name or f"caption_{enc_cfg['model']}_{time.strftime('%Y%m%d_%H%M%S')}"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"{run_name}.pt"
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best = float("-inf")

    mlflow.set_experiment(cfg.get("experiment", "captioning"))
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: v for k, v in cfg.items() if k not in ("limit_batches", "encoder")})
        mlflow.log_params({"encoder_model": enc_cfg["model"], "vocab_size": len(vocab),
                           "device": device.type,
                           "num_trainable_params": sum(p.numel() for p in trainable)})
        for epoch in range(1, cfg["epochs"] + 1):
            start = time.time()
            tr_loss = train_epoch(model, loaders["train"], criterion, optimizer, scaler,
                                  scheduler, device, limit, cfg.get("clip_grad", 1.0))
            # Greedy decoding during training (fast); beam search for the final numbers.
            va, _ = evaluate_loader(model, loaders["val"], vocab, device, 1, limit)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va["loss"])
            history["train_acc"].append(float("nan"))
            history["val_acc"].append(va["bleu4"])
            mlflow.log_metrics({"train_loss": tr_loss, **{f"val_{k}": v for k, v in va.items()}},
                               step=epoch)
            score = sign * va[monitor]
            improved = score > best
            if improved:
                best = score
                torch.save({"task": "captioning", "cfg": cfg, "enc_cfg": enc_cfg,
                            "vocab": vocab.itos, "epoch": epoch, f"val_{monitor}": va[monitor],
                            "state_dict": {k: v for k, v in model.state_dict().items()
                                           if not k.startswith("encoder.")},
                            "encoder_state_dict": model.encoder.state_dict()}, ckpt_path)
            print(f"epoch {epoch:3d}/{cfg['epochs']}  train loss {tr_loss:.3f}  |  "
                  f"val loss {va['loss']:.3f} BLEU-1 {va['bleu1']:.3f} BLEU-4 {va['bleu4']:.3f} "
                  f"ROUGE-L {va['rouge_l']:.3f}  ({time.time() - start:.0f}s)"
                  f"{'  *best' if improved else ''}")
            if stopper.step(score):
                print(f"early stopping: no improvement for {stopper.patience} epochs")
                break

        curves = plot_curves(history, Path("outputs/plots") / f"{run_name}_curves.png",
                             metric="val BLEU-4 (greedy)")
        best *= sign
        mlflow.log_metric(f"best_val_{monitor}", best)
        mlflow.log_artifact(str(curves))
        if cfg.get("log_checkpoint", True):
            mlflow.log_artifact(str(ckpt_path))
    print(f"best val {monitor} {best:.3f} -> {ckpt_path}")
    return ckpt_path, best


def load_captioner(path, device=None):
    """Returns (model, cfg, vocab)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg, vocab = ckpt["cfg"], Vocabulary(ckpt["vocab"])
    model = make_model(cfg, build_encoder({**ckpt["enc_cfg"], "pretrained": False}), len(vocab))
    enc = {f"encoder.{k}": v for k, v in ckpt["encoder_state_dict"].items()}
    model.load_state_dict({**ckpt["state_dict"], **enc})
    return model.to(device).eval(), cfg, vocab


def evaluate_captioner(ckpt_path, split="test", beam_size=3, limit_batches=None):
    """Final metrics + a CSV of every generated caption next to its references."""
    import pandas as pd

    device = get_device()
    model, cfg, vocab = load_captioner(ckpt_path, device)
    loaders = build_caption_loaders(vocab, cfg["image_size"], cfg["batch_size"],
                                    cfg.get("num_workers", 2), cfg.get("max_len", 40),
                                    augment=False)
    metrics, rows = evaluate_loader(model, loaders[split], vocab, device, beam_size,
                                    limit_batches)
    out = Path("outputs/captioning")
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{Path(ckpt_path).stem}_{split}_captions.csv"
    pd.DataFrame([{"position": p, "generated": g, "reference_1": r[0] if r else "",
                   "reference_2": r[1] if len(r) > 1 else ""} for p, g, r in rows]).to_csv(csv, index=False)
    return {f"{split}_{k}": v for k, v in metrics.items()}, csv


@torch.no_grad()
def caption_image(model, vocab, img, image_size, beam_size=3):
    from src.data.transforms import get_eval_transform

    device = next(model.parameters()).device
    x = get_eval_transform(image_size)(img.convert("RGB")).unsqueeze(0).to(device)
    ids = model.generate(x, vocab.stoi[START], vocab.stoi[END], beam_size)[0]
    return vocab.decode(ids)


def plot_caption_samples(ckpt_path, split="test", n=6, beam_size=3, seed=0):
    """Images with the generated caption and two reference captions."""
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device()
    model, cfg, vocab = load_captioner(ckpt_path, device)
    train_hf, test_hf = load_cub()
    hf = test_hf if split == "test" else train_hf
    idx = split_indices(train_hf, test_hf)[split]
    picks = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))[:n]
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 5.2), squeeze=False)
    for ax, p in zip(axes[0], picks):
        item = hf[idx[int(p)]]
        img = item["image"].convert("RGB")
        gen = caption_image(model, vocab, img, cfg["image_size"], beam_size)
        refs = captions_for(item["description"])[:2]
        ax.imshow(img)
        ax.axis("off")
        text = "GEN: " + gen + "\n" + "\n".join("REF: " + r for r in refs)
        ax.set_title("\n".join(textwrap.fill(t, 38) for t in text.split("\n")),
                     fontsize=7.5, loc="left")
    plt.tight_layout()
    out = Path("outputs/captioning") / f"{Path(ckpt_path).stem}_{split}_samples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=130)
    plt.close()
    return out
