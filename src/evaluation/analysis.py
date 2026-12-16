# Why does each model score what it scores? Evidence for the report's comparisons.
#
#   classification : error types, ensembles, input resolution, linear probes of
#                    the pretrained features, size / speed benchmark
#   colorization   : error vs how colourful the photo is, saturation of the output
#   captioning     : baselines that put BLEU in context, diversity, colour words
import time
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CubClassificationDataset, get_class_names
from src.data.transforms import get_eval_transform, get_tta_views
from src.training.trainer import get_device, load_checkpoint
from src.visualization.gradcam import load_split

OUT = Path("outputs/analysis")
NUM_WORKERS = 2  # set from the CLI; 0 is the safe choice on Windows
# Colour-blind-safe order; each model keeps its colour in every plot.
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=["#257de0", "#f47230", "#00b894", "#f2a600"])
# Colour words used to check captions against their references.
COLOURS = {"black", "white", "grey", "gray", "brown", "red", "orange", "yellow", "green",
           "blue", "purple", "pink", "tan", "beige", "teal", "gold", "golden", "rust",
           "iridescent", "turquoise", "cream"}


def _save(df, name):
    path = OUT / name
    df.to_csv(path, index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"saved {path}\n")
    return path


# -------------------------------------------------------------- classification

def species_group(name):
    """'Black footed Albatross' -> 'Albatross': the shared last word is a good
    stand-in for the bird family, i.e. for species that look alike."""
    return name.split()[-1]


def _loader(split, size, batch_size, limit_batches=None):
    ds, idx = load_split(split)
    if limit_batches:
        # Same images for every model, spread over the split (test is ordered by species).
        n = limit_batches * 16
        idx = idx[::max(1, len(idx) // n)][:n]
    data = CubClassificationDataset(ds, idx, get_class_names(ds), get_eval_transform(size))
    return DataLoader(data, batch_size=batch_size, num_workers=NUM_WORKERS)


@torch.no_grad()
def predict_probs(model, loader, tta=True):
    device = next(model.parameters()).device
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            views = get_tta_views(x) if tta else [x]
            p = torch.stack([model(v).float().softmax(1) for v in views]).mean(0)
        probs.append(p.cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def expected_calibration_error(probs, labels, bins=15):
    """Mean |confidence - accuracy| over confidence bins (Guo et al., 2017)."""
    conf, correct = probs.max(1), probs.argmax(1) == labels
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(conf[which == b].mean() - correct[which == b].mean()) * (which == b).mean()
               for b in range(bins) if (which == b).any())


def error_summary(name, probs, labels, groups):
    pred = probs.argmax(1)
    wrong = pred != labels
    same = groups[pred] == groups[labels]
    top5 = (np.argsort(-probs, 1)[:, :5] == labels[:, None]).any(1)
    return {"model": name, "accuracy": 1 - wrong.mean(), "top5": top5.mean(),
            "group_accuracy": same.mean(),
            "errors": int(wrong.sum()),
            "errors_in_same_group": float(same[wrong].mean()) if wrong.any() else 0.0,
            "mean_confidence": probs.max(1).mean(),
            "ece": expected_calibration_error(probs, labels)}


def confused_pairs(probs, labels, names, n=12):
    """Unordered species pairs with the most confusions in either direction."""
    pred, counts = probs.argmax(1), {}
    for t, p in zip(labels, pred):
        if t != p:
            key = tuple(sorted((int(t), int(p))))
            counts[key] = counts.get(key, 0) + 1
    rows = sorted(counts.items(), key=lambda kv: -kv[1])[:n]
    return pd.DataFrame([{"species_a": names[a], "species_b": names[b], "confusions": c,
                          "images_of_both": int(np.isin(labels, (a, b)).sum()),
                          "share_of_all_errors": c / max(1, (pred != labels).sum())}
                         for (a, b), c in rows])


def plot_confused_pairs(pairs, names, n=4):
    """One test photo of each species of the most confused pairs, side by side."""
    ds, idx = load_split("test")
    labels = np.array(ds["label"])
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for j, row in enumerate(pairs.head(n).itertuples()):
        for r, species in enumerate((row.species_a, row.species_b)):
            i = next(k for k in idx if labels[k] == names.index(species))
            axes[r, j].imshow(ds[i]["image"].convert("RGB").resize((300, 300)))
            axes[r, j].set_title(species, fontsize=9)
    fig.suptitle("Most confused species pairs (top vs bottom)")
    plt.tight_layout()
    plt.savefig(OUT / "confused_pairs.png", dpi=130)
    plt.close()


def plot_group_accuracy(table):
    ax = table.set_index("group").drop(columns="species").plot.barh(
        figsize=(8, 0.5 * len(table) + 2), width=0.8)
    ax.set_xlabel("test accuracy")
    ax.set_title("Accuracy per bird group (groups with 4+ species)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "group_accuracy.png", dpi=150)
    plt.close()


def analyse_errors(ckpts, limit_batches=None):
    """Error types per model and every ensemble, chosen on val, reported on test."""
    device, val, test = get_device(), {}, {}
    for path in ckpts:
        name = Path(path).stem
        model, cfg, names = load_checkpoint(path, device)
        for store, split in ((val, "val"), (test, "test")):
            store[name], labels = predict_probs(
                model, _loader(split, cfg["image_size"], cfg["batch_size"], limit_batches))
            if split == "val":
                y_val = labels
            else:
                y_test = labels
        del model
    groups = np.array([species_group(n) for n in names])

    _save(pd.DataFrame([error_summary(n, p, y_test, groups) for n, p in test.items()]),
          "classification_errors.csv")

    rows = []
    for k in range(1, len(test) + 1):
        for combo in combinations(test, k):
            rows.append({"models": "+".join(combo),
                         "val_accuracy": (np.mean([val[c] for c in combo], 0).argmax(1) == y_val).mean(),
                         "test_accuracy": (np.mean([test[c] for c in combo], 0).argmax(1) == y_test).mean()})
    ensembles = pd.DataFrame(rows).sort_values("val_accuracy", ascending=False)
    _save(ensembles, "ensembles.csv")

    correct = np.stack([p.argmax(1) == y_test for p in test.values()])
    print(f"test images every model gets right: {correct.all(0).mean():.1%}, "
          f"every model gets wrong: {(~correct).all(0).mean():.1%}")

    best = max(val, key=lambda n: (val[n].argmax(1) == y_val).mean())
    print(f"most confused pairs of the best model on val ({best}):")
    pairs = confused_pairs(test[best], y_test, names)
    _save(pairs, "confused_pairs.csv")
    plot_confused_pairs(pairs, list(names))

    sizes = pd.Series(groups).value_counts()
    table = []
    for g in sizes[sizes >= 4].index:
        mask = groups[y_test] == g
        if mask.any():
            table.append({"group": g, "species": int(sizes[g]),
                          **{n: (p.argmax(1) == y_test)[mask].mean() for n, p in test.items()}})
    table = pd.DataFrame(table).sort_values(best)
    _save(table, "group_accuracy.csv")
    plot_group_accuracy(table)


def analyse_resolution(ckpts, sizes=(128, 224, 320, 384, 448), limit_batches=None):
    """Val accuracy of each trained model when only the test-time input size changes."""
    rows = []
    for path in ckpts:
        model, cfg, _ = load_checkpoint(path)
        for size in sizes:
            probs, y = predict_probs(model, _loader("val", size, cfg["batch_size"], limit_batches),
                                     tta=False)
            rows.append({"model": Path(path).stem, "trained_at": cfg["image_size"],
                         "tested_at": size, "val_accuracy": (probs.argmax(1) == y).mean()})
        del model
    df = pd.DataFrame(rows)
    _save(df, "resolution.csv")
    for name, part in df.groupby("model", sort=False):
        plt.plot(part["tested_at"], part["val_accuracy"], marker="o",
                 label=f"{name} (trained at {part['trained_at'].iloc[0]})")
    plt.xlabel("input size at test time (px)")
    plt.ylabel("validation accuracy")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "resolution.png", dpi=150)
    plt.close()


def linear_probe(ckpts, size=224, batch_size=32, limit_batches=None):
    """Quality of the PRETRAINED features alone: a logistic regression on the
    pooled features of the untouched encoder, trained on train, scored on val.

    All encoders get the same input size, so the only things that differ are
    the architecture and the data it was pretrained on.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.data.dataset import load_cub
    from src.data.loaders import split_indices
    from src.models.factory import build_encoder

    device = get_device()
    train_hf, test_hf = load_cub()
    idx = split_indices(train_hf, test_hf)

    def features(encoder, indices):
        if limit_batches:
            indices = indices[:limit_batches * batch_size]
        data = CubClassificationDataset(train_hf, indices, get_class_names(train_hf),
                                        get_eval_transform(size))
        feats, labels = [], []
        for x, y in DataLoader(data, batch_size=batch_size, num_workers=NUM_WORKERS):
            with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
                feats.append(encoder(x.to(device)).mean((2, 3)).float().cpu())
            labels.append(y)
        return torch.cat(feats).numpy(), torch.cat(labels).numpy()

    rows, seen = [], set()
    for path in ckpts:
        cfg = torch.load(path, map_location="cpu", weights_only=False)["cfg"]
        if not cfg.get("pretrained") or cfg["model"] in seen:
            continue
        seen.add(cfg["model"])
        encoder = build_encoder({k: cfg[k] for k in ("model", "weights") if k in cfg}).to(device).eval()
        (xt, yt), (xv, yv) = features(encoder, idx["train"]), features(encoder, idx["val"])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500))
        clf.fit(xt, yt)
        rows.append({"encoder": cfg["model"], "pretraining": cfg.get("weights") or "ImageNet-1k",
                     "input": size, "feature_dim": xt.shape[1],
                     "probe_val_accuracy": clf.score(xv, yv)})
        del encoder
    _save(pd.DataFrame(rows), "linear_probe.csv")


def benchmark(ckpts, repeats=30):
    """Size, compute and speed of each classifier at its own input resolution."""
    from torch.utils.flop_counter import FlopCounterMode

    device, rows = get_device(), []
    for path in ckpts:
        model, cfg, _ = load_checkpoint(path, device)
        size = cfg["image_size"]
        x = torch.randn(1, 3, size, size, device=device)
        cuda = device.type == "cuda"
        with torch.no_grad():
            with FlopCounterMode(display=False) as counter:
                model(x)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            times = []
            for i in range(repeats + 5):
                if cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.autocast(device.type, enabled=cuda):
                    model(x)
                if cuda:
                    torch.cuda.synchronize()
                if i >= 5:  # the first passes include warm-up
                    times.append(time.perf_counter() - start)
        rows.append({"model": Path(path).stem, "input": size,
                     "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                     # the counter reports multiply + add; GMACs is the usual "FLOPs" of papers
                     "GMACs": counter.get_total_flops() / 2e9,
                     "latency_ms": 1000 * float(np.median(times)),
                     "peak_memory_MB": torch.cuda.max_memory_allocated() / 2**20 if cuda else float("nan"),
                     "checkpoint_MB": Path(path).stat().st_size / 2**20,
                     "device": torch.cuda.get_device_name() if cuda else "cpu"})
        del model
    _save(pd.DataFrame(rows), "benchmark.csv")


def analyse_classification(ckpts, limit_batches=None):
    OUT.mkdir(parents=True, exist_ok=True)
    benchmark(ckpts)
    analyse_errors(ckpts, limit_batches)
    analyse_resolution(ckpts, limit_batches=limit_batches)
    linear_probe(ckpts, limit_batches=limit_batches)


# ---------------------------------------------------------------- colorization

@torch.no_grad()
def analyse_colorization(ckpts, limit_batches=None, n_samples=6):
    """PSNR by how colourful the real photo is, plus how saturated the output is."""
    from src.data.color import AB_SCALE, merge_lab, split_lab
    from src.data.loaders import build_colorization_loaders
    from src.evaluation.metrics import psnr
    from src.training.colorization import load_colorizer

    OUT.mkdir(parents=True, exist_ok=True)
    device, rows, columns = get_device(), [], []
    for path in ckpts:
        model, cfg = load_colorizer(path, device)
        loader = build_colorization_loaders(cfg["image_size"], cfg["batch_size"], NUM_WORKERS)["test"]
        score, gray_score, chroma, pred_chroma = [], [], [], []
        for i, rgb in enumerate(loader):
            if limit_batches and i >= limit_batches:
                break
            rgb = rgb.to(device)
            L, ab = split_lab(rgb)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                pred = model(L)
            pred = pred.float()
            score.append(psnr(merge_lab(L, pred), rgb).cpu())
            gray_score.append(psnr(merge_lab(L, torch.zeros_like(ab)), rgb).cpu())
            chroma.append((ab * AB_SCALE).norm(dim=1).flatten(1).mean(1).cpu())
            pred_chroma.append((pred * AB_SCALE).norm(dim=1).flatten(1).mean(1).cpu())
        score, gray_score, chroma, pred_chroma = (
            torch.cat(v).numpy() for v in (score, gray_score, chroma, pred_chroma))
        edges = np.quantile(chroma, [1 / 3, 2 / 3])
        tercile = np.digitize(chroma, edges)
        for t, label in enumerate(["dull third", "middle third", "colourful third"]):
            m = tercile == t
            rows.append({"model": Path(path).stem, "photos": label, "psnr": score[m].mean(),
                         "psnr_gray": gray_score[m].mean(),
                         "gain_dB": (score[m] - gray_score[m]).mean(),
                         "true_chroma": chroma[m].mean(), "output_chroma": pred_chroma[m].mean()})
        rows.append({"model": Path(path).stem, "photos": "all", "psnr": score.mean(),
                     "psnr_gray": gray_score.mean(), "gain_dB": (score - gray_score).mean(),
                     "true_chroma": chroma.mean(), "output_chroma": pred_chroma.mean()})
        print(f"{Path(path).stem}: beats the gray image on {(score > gray_score).mean():.1%} of photos")

        picks = torch.randperm(len(loader.dataset), generator=torch.Generator().manual_seed(1))[:n_samples]
        rgb = torch.stack([loader.dataset[int(i)] for i in picks]).to(device)
        L, ab = split_lab(rgb)
        if not columns:
            columns = [("input", merge_lab(L, torch.zeros_like(ab))), ("ground truth", rgb)]
        columns.insert(-1, (Path(path).stem, merge_lab(L, model(L))))
        del model
    _save(pd.DataFrame(rows), "colorization.csv")

    fig, axes = plt.subplots(n_samples, len(columns),
                             figsize=(2.4 * len(columns), 2.4 * n_samples), squeeze=False)
    for c, (title, imgs) in enumerate(columns):
        axes[0, c].set_title(title, fontsize=10)
        for r in range(n_samples):
            axes[r, c].imshow(imgs[r].permute(1, 2, 0).cpu().numpy())
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "colorization_models.png", dpi=130)
    plt.close()


# ------------------------------------------------------------------ captioning

def colour_precision(refs, hyps):
    """Share of the colour words in generated captions that a human also used."""
    hit = total = 0
    for rs, h in zip(refs, hyps):
        seen = {w for r in rs for w in r} & COLOURS
        words = set(h) & COLOURS
        hit, total = hit + len(words & seen), total + len(words)
    return hit / max(total, 1)


def caption_row(name, refs, hyps):
    from src.evaluation.metrics import caption_metrics

    return {"captions": name, **caption_metrics(refs, hyps),
            "colour_precision": colour_precision(refs, hyps),
            "unique_captions": len({" ".join(h) for h in hyps}) / max(len(hyps), 1),
            "words_used": len({w for h in hyps for w in h}),
            "mean_length": float(np.mean([len(h) for h in hyps]))}


def analyse_captioning(ckpts, limit_batches=None, beam_sizes=(1, 3, 5)):
    """Model captions next to three reference points: the model's own captions
    given to the WRONG images (how much BLEU does generic bird language earn?),
    the single most typical training caption for every image, and a human
    (one reference scored against the other nine)."""
    from src.data.captions import captions_for, tokenize
    from src.data.dataset import load_cub
    from src.data.loaders import build_caption_loaders, split_indices
    from src.training.captioning import evaluate_loader, load_captioner

    OUT.mkdir(parents=True, exist_ok=True)
    device, rows, refs = get_device(), [], None
    for path in ckpts:
        model, cfg, vocab = load_captioner(path, device)
        loader = build_caption_loaders(vocab, cfg["image_size"], cfg["batch_size"],
                                       NUM_WORKERS, cfg.get("max_len", 40), augment=False)["test"]
        name = Path(path).stem
        for beam in beam_sizes:
            _, out = evaluate_loader(model, loader, vocab, device, beam, limit_batches)
            hyps = [tokenize(h) for _, h, _ in out]
            refs = [[tokenize(c) for c in r] for _, _, r in out]
            rows.append(caption_row(f"{name} beam {beam}", refs, hyps))
            if beam == 3:
                order = np.random.default_rng(0).permutation(len(hyps))
                rows.append(caption_row(f"{name} beam 3, wrong images", refs, [hyps[i] for i in order]))
        del model

    train_hf, test_hf = load_cub()
    train = [c for d in train_hf.select(split_indices(train_hf, test_hf)["train"])["description"]
             for c in captions_for(d)]
    typical = pd.Series([" ".join(tokenize(c)) for c in train]).value_counts().index[0].split()
    rows.append(caption_row("most common training caption", refs, [typical] * len(refs)))
    multi = [r for r in refs if len(r) > 1]
    rows.append(caption_row("human (1 vs the rest)", [r[1:] for r in multi], [r[0] for r in multi]))
    print("most common training caption:", " ".join(typical))
    _save(pd.DataFrame(rows), "captioning.csv")
