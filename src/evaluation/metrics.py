# accuracy, precision, recall, F1, confusion matrix
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def classification_metrics(y_true, y_pred):
    """Macro averages weight every species equally (classes are ~balanced anyway)."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def top_k_accuracy(logits, y_true, k=5):
    """Fraction of samples whose true class is among the k highest logits."""
    top = logits.topk(k, dim=1).indices
    return (top == y_true.unsqueeze(1)).any(dim=1).float().mean().item()


def confusion(y_true, y_pred, num_classes):
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


# ---------------------------------------------------------------- colorization

def psnr(pred, target, max_val=1.0):
    """Peak signal-to-noise ratio per image, in dB (higher is better).

    10 * log10(MAX^2 / MSE): +3 dB means half the squared pixel error.
    pred, target: (B, 3, H, W) RGB in [0, 1]. Returns a (B,) tensor.
    """
    import torch

    mse = ((pred - target) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(max_val ** 2 / mse)


def mae(pred, target):
    """Mean absolute error per image, on the 0-255 pixel scale. Returns (B,)."""
    return (pred - target).abs().flatten(1).mean(1) * 255


# ------------------------------------------------------------------ captioning

def _ngrams(tokens, n):
    from collections import Counter

    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(references, hypotheses, max_n=4):
    """Corpus BLEU-1..max_n (Papineni et al., 2002), as in nltk / coco-caption.

    references: list (per image) of lists of token lists; hypotheses: list of
    token lists. n-gram counts are clipped by the maximum count in any
    reference; the brevity penalty uses the reference length closest to each
    hypothesis. Returns {'bleu1': ..., 'bleu4': ...}.
    """
    import math

    matches, totals = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for refs, hyp in zip(references, hypotheses):
        if not refs:
            continue
        hyp_len += len(hyp)
        ref_len += min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]
        for n in range(1, max_n + 1):
            counts = _ngrams(hyp, n)
            max_ref = {}
            for r in refs:
                for g, c in _ngrams(r, n).items():
                    max_ref[g] = max(max_ref.get(g, 0), c)
            matches[n - 1] += sum(min(c, max_ref.get(g, 0)) for g, c in counts.items())
            totals[n - 1] += max(0, len(hyp) - n + 1)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    out, log_sum = {}, 0.0
    for n in range(1, max_n + 1):
        p = matches[n - 1] / totals[n - 1] if totals[n - 1] else 0.0
        log_sum += math.log(p) if p > 0 else -math.inf
        out[f"bleu{n}"] = bp * math.exp(log_sum / n) if log_sum > -math.inf else 0.0
    return out


def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(references, hypotheses, beta=1.2):
    """ROUGE-L F-score (Lin, 2004) averaged over images, coco-caption style:
    precision and recall of the longest common subsequence, taking the best
    reference for each; beta > 1 weights recall more."""
    scores = []
    for refs, hyp in zip(references, hypotheses):
        if not refs or not hyp:
            scores.append(0.0)
            continue
        lcs = [_lcs(r, hyp) for r in refs]
        prec = max(l / len(hyp) for l in lcs)
        rec = max(l / len(r) for l, r in zip(lcs, refs))
        scores.append(0.0 if prec == 0 or rec == 0 else
                      (1 + beta ** 2) * prec * rec / (rec + beta ** 2 * prec))
    return sum(scores) / max(1, len(scores))


def caption_metrics(references, hypotheses):
    return {**corpus_bleu(references, hypotheses), "rouge_l": rouge_l(references, hypotheses)}
