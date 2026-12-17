# From Pixels to Language - CSE 485/488 Deep Learning

One visual encoder, three tasks on CUB-200-2011: bird species classification, colorization of
gray photos and caption generation. Environment and dataset setup: see [SETUP.md](SETUP.md).
The full report is [report/report.pdf](report/report.pdf).

## Results (official test split, 5,793 images)

| Task | Model | Result |
|---|---|---|
| Classification | scratch CNN | 49.6% top-1 |
| | ResNet-18 | 75.5% (77.1% with TTA) |
| | ConvNeXt-Tiny | 84.8% (84.9% with TTA) |
| | **RegNetY-16GF (final)** | **89.3% (89.5% with TTA)**, 98.2% top-5 |
| Colorization | leaving the photo gray | 22.68 dB PSNR |
| | U-Net, ConvNeXt encoder | 24.76 dB, MAE 11.12 |
| | **U-Net, RegNet encoder (final)** | **25.21 dB, MAE 10.62** |
| Captioning | one fixed caption for all photos | 0.575 BLEU-4 |
| | Transformer, ConvNeXt encoder | 0.678 BLEU-4, 0.755 ROUGE-L |
| | **Transformer, RegNet encoder (final)** | **0.686 BLEU-4, 0.758 ROUGE-L** |

## Task 1: Classification

Train (hyperparameters live in `configs/`, any of them can be overridden from the CLI):

    python -m src.cli train --task classification --config configs/cls_scratch.yaml

Configs:

| Config | Model | What trains |
|---|---|---|
| `configs/cls_scratch.yaml` | 5-block CNN, random init (baseline) | everything |
| `configs/cls_transfer_frozen.yaml` | ResNet-18, ImageNet weights | only the 200-class head (feature extraction) |
| `configs/cls_transfer.yaml` | ResNet-18, ImageNet weights | everything; encoder at 10x lower lr (fine-tuning) |

Quick smoke test (3 batches per epoch, 2 epochs):

    python -m src.cli train --task classification --config configs/cls_scratch.yaml --epochs 2 --limit-batches 3 --run-name smoke

The best checkpoint (by validation accuracy) is saved to `outputs/checkpoints/<run_name>.pt`
and the training curves to `outputs/plots/`.

Final evaluation on the test set (metrics JSON + confusion matrix in `outputs/eval/`):

    python -m src.cli evaluate --task classification --checkpoint outputs/checkpoints/<run_name>.pt

One table of every evaluated model (config, best val accuracy, test metrics) in
`outputs/eval/model_comparison.csv`:

    python -m src.cli compare --task classification

Inference on one image (top-5 species):

    python -m src.cli predict --task classification --image path/to/bird.jpg --checkpoint outputs/checkpoints/<run_name>.pt

Grad-CAM heatmaps (correct vs wrong predictions per model; with 2+ checkpoints also a
side-by-side comparison on the same images), saved to `outputs/gradcam/`:

    python -m src.cli explain --task classification --checkpoint outputs/checkpoints/scratch.pt outputs/checkpoints/resnet18_finetune.pt

## Milestone 2: fighting overfitting (Task 1 revisited)

Milestone 1 models overfit (train/val gaps of 49 and 27 points). The Milestone 2
configs add, all switchable from YAML:

| Technique | Config key | Why |
|---|---|---|
| Heavy augmentation: RandomResizedCrop(0.25-1), TrivialAugmentWide, rotation, blur, RandomErasing | `augmentation: heavy` | many different views of each of the ~24 training images per class |
| MixUp / CutMix | `mixup_alpha`, `cutmix_alpha`, `mix_prob` | the model cannot memorise single images |
| Label smoothing, dropout, weight decay (not on norms/biases) | `label_smoothing`, `dropout`, `weight_decay` | less over-confident outputs, smaller weights |
| Stochastic depth (ConvNeXt / EfficientNet) | `drop_path` | randomly drops residual blocks while training |
| EMA of the weights | `ema_decay` | the averaged weights generalise better than the last step's |
| Warm-up + per-step cosine lr, gradient clipping | `warmup_epochs`, `clip_grad` | protects the pretrained weights from the random head's early gradients |
| Partial fine-tuning | `freeze_stages` | the first stages keep their generic ImageNet filters |
| Early stopping | `early_stopping_patience` | stops once val accuracy stops improving |
| Higher resolution, stronger backbones | `image_size`, `model`, `weights` | fine-grained field marks need pixels; better pretraining transfers better |

Every run also logs `train_clean_accuracy` (training images without
augmentation) and `generalization_gap` = clean train acc - val acc to MLflow:
that is the overfitting number to report.

| Config | Model | Notes |
|---|---|---|
| `configs/cls_resnet18_heavy.yaml` | ResNet-18, 224 px | Milestone 1 fine-tuning + the new recipe: the ablation that isolates its effect |
| `configs/cls_scratch_heavy.yaml` | scratch CNN, 128 px | required from-scratch baseline with the new recipe |
| `configs/cls_resnet50_448.yaml` | ResNet-50 (V2 weights), 448 px | |
| `configs/cls_convnext_tiny_448.yaml` | ConvNeXt-Tiny, 448 px | 84.9% test (TTA); second encoder compared in Tasks 2.1 / 2.2 |
| `configs/cls_regnet_swag.yaml` | RegNetY-16GF, SWAG weights, 384 px | best classifier: 89.5% test (TTA) |

Test-time augmentation (original + mirrored) and ensembles of several checkpoints:

    python -m src.cli evaluate --task classification --checkpoint outputs/checkpoints/convnext_tiny_448.pt --tta
    python -m src.cli evaluate --task classification --checkpoint outputs/checkpoints/a.pt outputs/checkpoints/b.pt --tta --name ensemble

Why does each model score what it scores? Error types (similar species or not),
most confused pairs, every ensemble (chosen on val), accuracy vs input size,
linear probes of the pretrained features, parameters / GMACs / latency. Tables
and plots go to `outputs/analysis/` (add `--num-workers 0` on Windows):

    python -m src.cli analyze --task classification --checkpoint outputs/checkpoints/scratch_heavy.pt outputs/checkpoints/resnet18_heavy.pt outputs/checkpoints/convnext_tiny_448.pt outputs/checkpoints/regnet_swag.pt

New augmentation figures (`outputs/eda/augmentation_heavy.png`, `mixup_cutmix.png`):

    python -m src.visualization.aug_plots

## Task 2.1: Colorization

A U-Net whose encoder is the Task 1 classifier's encoder. It predicts the a/b
channels of Lab colour space from the L (grayscale) channel. The decoder trains
alone for the first epochs, then the encoder is fine-tuned at a 10x lower lr.

    python -m src.cli train --task colorization --config configs/color_unet.yaml --encoder-checkpoint outputs/checkpoints/convnext_tiny_448.pt --run-name color_convnext
    python -m src.cli evaluate --task colorization --checkpoint outputs/checkpoints/color_convnext.pt
    python -m src.cli predict --task colorization --image path/to/bird.jpg --checkpoint outputs/checkpoints/color_convnext.pt

The same with the RegNet encoder, then PSNR by how colourful the photo is and
how saturated each model's output is:

    python -m src.cli train --task colorization --config configs/color_unet.yaml --encoder-checkpoint outputs/checkpoints/regnet_swag.pt --run-name color_regnet
    python -m src.cli analyze --task colorization --checkpoint outputs/checkpoints/color_convnext.pt outputs/checkpoints/color_regnet.pt

Metrics: PSNR (dB) and MAE (0-255 pixel scale) on RGB, plus `psnr_gray`, the
score of leaving the image gray (the baseline to beat). Sample grids
(gray / output / ground truth) go to `outputs/colorization/`.

## Task 2.2: Captioning

The Task 1 encoder is frozen. Its feature grid (7x7 at 224 px) becomes visual
tokens for a 3-layer Transformer decoder trained with teacher forcing. Decoding
uses beam search with repeated-trigram blocking. The vocabulary is built from
the train split only.

    python -m src.cli train --task captioning --config configs/caption_transformer.yaml --encoder-checkpoint outputs/checkpoints/convnext_tiny_448.pt --run-name caption_convnext
    python -m src.cli evaluate --task captioning --checkpoint outputs/checkpoints/caption_convnext.pt --beam-size 3
    python -m src.cli predict --task captioning --image path/to/bird.jpg --checkpoint outputs/checkpoints/caption_convnext.pt

The same with the RegNet encoder, then the baselines that put BLEU in context
(captions given to the wrong images, one fixed caption, a human) and colour-word
precision:

    python -m src.cli train --task captioning --config configs/caption_transformer.yaml --encoder-checkpoint outputs/checkpoints/regnet_swag.pt --run-name caption_regnet
    python -m src.cli analyze --task captioning --checkpoint outputs/checkpoints/caption_convnext.pt outputs/checkpoints/caption_regnet.pt

`configs/caption_transformer_loss.yaml` is the same model with one change: the best epoch
is chosen by validation loss instead of validation BLEU-4 (`monitor: loss`).

Metrics: corpus BLEU-1..4 against all ~10 reference captions, and ROUGE-L.
Every generated test caption is saved next to its references in
`outputs/captioning/<run>_test_captions.csv`.

Without `--encoder-checkpoint`, both tasks fall back to the ImageNet encoder in
the config's `encoder:` entry.

## Training on Kaggle

The Milestone 2 models were trained on a Kaggle T4 with the runner notebooks, which
only call the CLI above: `kaggle_A_classification` (scratch, ResNet-18, ConvNeXt),
`kaggle_B_regnet`, `kaggle_C_color_caption` (ConvNeXt encoder),
`kaggle_D_regnet_analysis` (RegNet encoder + model analysis) and `kaggle_E_caption_loss`
(captioning with the best epoch chosen by validation loss).

## Hyperparameter tuning

Grid search and random search over the scratch CNN, same budget and bounds
(search space in `configs/tune_scratch.yaml`):

    python -m src.cli tune --task classification --config configs/tune_scratch.yaml --method both

Per-trial results go to `outputs/tuning/{grid,random}_results.csv`, the comparison
(best score, trials, time to best) to `outputs/tuning/comparison.csv`, plus
`best_so_far.png` and `grid_heatmap.png`. Rerunning the command skips finished
trials, so an interrupted search resumes where it stopped.

## Experiment tracking

Every run logs its config, per-epoch metrics, curves and checkpoint to MLflow. Browse them with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

## Report

The report is `report/report.docx` (`report.tex` is the old Milestone 1 version). Rebuild the
figures from `outputs/` and MLflow, then the Word file (needs the `docx` npm package;
open it in Word once to fill in the table of contents):

    python report/make_figures.py
    python report/make_diagrams.py
    python -m report.make_figures_m2
    node report/make_docx.js
