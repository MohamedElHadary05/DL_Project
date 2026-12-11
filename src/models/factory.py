# build_model(cfg) -> swap encoders without touching the trainer
from src.models.pretrained import ENCODERS, build_pretrained_encoder
from src.models.scratch_cnn import Classifier, ScratchEncoder


def build_encoder(cfg):
    """Encoder only: shared by the classifier, the colorization U-Net and the
    caption model, so all three tasks use the same backbone code."""
    name = cfg["model"]
    if name == "scratch_cnn":
        return ScratchEncoder(widths=tuple(cfg.get("widths", (32, 64, 128, 256, 512))))
    if name in ENCODERS:
        return build_pretrained_encoder(
            name,
            pretrained=cfg.get("pretrained", True),
            weights=cfg.get("weights"),
            freeze=cfg.get("freeze_encoder", False),
            freeze_stages=cfg.get("freeze_stages", 0),
            drop_path=cfg.get("drop_path", 0.0),
        )
    raise ValueError(f"unknown model '{name}', choose from "
                     f"{sorted(['scratch_cnn', *ENCODERS])}")


def build_model(cfg, num_classes):
    return Classifier(build_encoder(cfg), num_classes, dropout=cfg.get("dropout", 0.3))


def load_encoder(ckpt_path, freeze_stages=0):
    """The encoder of a trained classifier checkpoint, plus the config it needs
    to be rebuilt. This is how colorization and captioning reuse Task 1."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enc_cfg = {k: ckpt["cfg"][k] for k in ("model", "widths", "weights") if k in ckpt["cfg"]}
    enc_cfg.update(pretrained=False, freeze_stages=freeze_stages)
    encoder = build_encoder(enc_cfg)
    state = {k.removeprefix("encoder."): v for k, v in ckpt["state_dict"].items()
             if k.startswith("encoder.")}
    encoder.load_state_dict(state)
    return encoder, enc_cfg


def encoder_from_cfg(cfg):
    """`encoder_checkpoint` (a Task 1 classifier) if given, else a fresh encoder
    described by cfg['encoder'] (e.g. {model: resnet18, pretrained: true})."""
    if cfg.get("encoder_checkpoint"):
        return load_encoder(cfg["encoder_checkpoint"], cfg.get("freeze_stages", 0))
    enc_cfg = dict(cfg["encoder"])
    enc_cfg.setdefault("freeze_stages", cfg.get("freeze_stages", 0))
    return build_encoder(enc_cfg), enc_cfg
