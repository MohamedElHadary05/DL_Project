# batch-level regularization (MixUp / CutMix), weight EMA, lr schedule
import math

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torchvision.transforms import v2


class BatchMixer:
    """With probability `prob`, replace a batch by MixUp or CutMix (50/50).

    MixUp blends two images and their labels; CutMix pastes a box of one image
    into another and mixes the labels by box area (Zhang et al. 2018; Yun et
    al. 2019). Both stop the network from memorising single training images,
    which is exactly the overfitting seen in Milestone 1. Targets become soft
    (B x num_classes) and nn.CrossEntropyLoss accepts them directly.
    """

    def __init__(self, num_classes, mixup_alpha=0.0, cutmix_alpha=0.0, prob=1.0):
        ops = []
        if mixup_alpha > 0:
            ops.append(v2.MixUp(alpha=mixup_alpha, num_classes=num_classes))
        if cutmix_alpha > 0:
            ops.append(v2.CutMix(alpha=cutmix_alpha, num_classes=num_classes))
        self.op = v2.RandomChoice(ops) if ops else None
        self.prob = prob

    @property
    def enabled(self):
        return self.op is not None

    def __call__(self, x, y):
        if self.op is None or torch.rand(1).item() >= self.prob:
            return x, y
        return self.op(x, y)

    @classmethod
    def from_cfg(cls, cfg, num_classes):
        return cls(num_classes, cfg.get("mixup_alpha", 0.0), cfg.get("cutmix_alpha", 0.0),
                   cfg.get("mix_prob", 1.0))


def make_ema(model, decay):
    """Exponential moving average of the weights (and BN buffers).

    The averaged model sits in a flatter region of the loss surface and
    usually generalises better than the last raw weights. decay=0.998 with
    ~150 steps/epoch averages over roughly the last 3-4 epochs.
    """
    if not decay:
        return None
    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)


def warmup_cosine(optimizer, total_steps, warmup_steps):
    """Per-step schedule: linear warm-up from ~0, then cosine decay to 0.

    Warm-up protects the pretrained weights from the large, noisy gradients
    of the randomly initialised head in the first iterations.
    """
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class EarlyStopping:
    """Stop when the monitored score has not improved for `patience` epochs."""

    def __init__(self, patience=None):
        self.patience = patience
        self.best, self.bad_epochs = -math.inf, 0

    def step(self, score):
        """Returns True if training should stop."""
        if score > self.best:
            self.best, self.bad_epochs = score, 0
            return False
        self.bad_epochs += 1
        return bool(self.patience) and self.bad_epochs >= self.patience
