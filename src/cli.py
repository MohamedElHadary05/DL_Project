import argparse
import json
from pathlib import Path

import yaml

TASKS = ['classification', 'colorization', 'captioning']


def load_config(path, overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def save_json(metrics, name, split="test"):
    out = Path("outputs/eval")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}_{split}_metrics.json"
    path.write_text(json.dumps(metrics, indent=2))
    return path


def print_metrics(metrics):
    for k, v in metrics.items():
        print(f"{k:22s} {v:.4f}")


def cmd_train(args):
    cfg = load_config(args.config, {"epochs": args.epochs, "lr": args.lr,
                                    "batch_size": args.batch_size,
                                    "num_workers": args.num_workers,
                                    "limit_batches": args.limit_batches,
                                    "encoder_checkpoint": args.encoder_checkpoint})
    if args.task == 'classification':
        from src.training.trainer import train_classifier
        train_classifier(cfg, run_name=args.run_name)
    elif args.task == 'colorization':
        from src.training.colorization import train_colorizer
        train_colorizer(cfg, run_name=args.run_name)
    else:
        from src.training.captioning import train_captioner
        train_captioner(cfg, run_name=args.run_name)


def cmd_tune(args):
    from src.training.tuning import compare_searches, run_search

    with open(args.config) as f:
        tune_cfg = yaml.safe_load(f)
    overrides = {k: v for k, v in {"epochs": args.epochs, "num_workers": args.num_workers,
                                   "limit_batches": args.limit_batches}.items()
                 if v is not None}
    methods = ["grid", "random"] if args.method == "both" else [args.method]
    for method in methods:
        run_search(method, tune_cfg, overrides)
    compare_searches(tune_cfg)


def cmd_evaluate(args):
    stem = args.name or "+".join(Path(c).stem for c in args.checkpoint)
    if args.task == 'classification':
        from src.evaluation.metrics import confusion
        from src.training.trainer import evaluate_classifier
        from src.visualization.training_plots import plot_confusion

        if args.tta:
            stem += "_tta"
        metrics, y_pred, y_true, class_names = evaluate_classifier(
            args.checkpoint, limit_batches=args.limit_batches, tta=args.tta)
        print_metrics(metrics)
        print(f"saved {save_json(metrics, stem)}")
        cm = confusion(y_true, y_pred, len(class_names))
        print(f"saved {plot_confusion(cm, Path('outputs/eval') / f'{stem}_confusion.png', f'Test confusion: {stem}')}")
        return
    if len(args.checkpoint) > 1:
        raise SystemExit("ensembles are only supported for classification")
    if args.task == 'colorization':
        from src.training.colorization import evaluate_colorizer, plot_colorization_samples

        metrics = evaluate_colorizer(args.checkpoint[0], args.split, args.limit_batches)
        print_metrics(metrics)
        print(f"saved {save_json(metrics, stem, args.split)}")
        print(f"saved {plot_colorization_samples(args.checkpoint[0], args.split)}")
    else:
        from src.training.captioning import evaluate_captioner, plot_caption_samples

        metrics, csv = evaluate_captioner(args.checkpoint[0], args.split, args.beam_size,
                                          args.limit_batches)
        print_metrics(metrics)
        print(f"saved {save_json(metrics, stem, args.split)}")
        print(f"saved {csv}")
        print(f"saved {plot_caption_samples(args.checkpoint[0], args.split, beam_size=args.beam_size)}")


def cmd_compare(args):
    from src.evaluation.summary import model_comparison

    df, path = model_comparison()
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"saved {path}")


def cmd_explain(args):
    from src.visualization.gradcam import plot_comparison, plot_correct_wrong

    for ckpt in args.checkpoint:
        print(f"saved {plot_correct_wrong(ckpt, args.split, args.n, args.seed)}")
    if len(args.checkpoint) > 1:
        print(f"saved {plot_comparison(args.checkpoint, args.split, args.n, args.seed)}")


def cmd_analyze(args):
    from src.evaluation import analysis

    analysis.NUM_WORKERS = args.num_workers
    {"classification": analysis.analyse_classification,
     "colorization": analysis.analyse_colorization,
     "captioning": analysis.analyse_captioning}[args.task](args.checkpoint, args.limit_batches)


def predict_classification(args, img):
    import torch

    from src.data.transforms import get_eval_transform, get_tta_views
    from src.training.trainer import load_checkpoint

    model, cfg, class_names = load_checkpoint(args.checkpoint)
    device = next(model.parameters()).device
    x = get_eval_transform(cfg["image_size"])(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.stack([model(v).softmax(1)[0] for v in get_tta_views(x)]).mean(0)
    top = probs.topk(args.top_k)
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"{p:6.1%}  {class_names[i]}")


def predict_colorization(args, img):
    from src.training.colorization import colorize_image, load_colorizer

    model, cfg = load_colorizer(args.checkpoint)
    gray, color = colorize_image(model, img, cfg["image_size"])
    out = Path(args.output or f"outputs/colorization/{Path(args.image).stem}_colorized.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    color.save(out)
    gray.save(out.with_name(out.stem + "_gray.png"))
    print(f"saved {out} (and the grayscale input next to it)")


def predict_captioning(args, img):
    from src.training.captioning import caption_image, load_captioner

    model, cfg, vocab = load_captioner(args.checkpoint)
    print(caption_image(model, vocab, img, cfg["image_size"], args.beam_size))


def cmd_predict(args):
    from PIL import Image

    img = Image.open(args.image).convert("RGB")
    {"classification": predict_classification, "colorization": predict_colorization,
     "captioning": predict_captioning}[args.task](args, img)


def main():
    parser = argparse.ArgumentParser(description='From Pixels to Language')
    sub = parser.add_subparsers(dest='command', required=True)

    train = sub.add_parser('train', help='train a model from a YAML config')
    train.add_argument('--task', required=True, choices=TASKS)
    train.add_argument('--config', required=True)
    train.add_argument('--run-name', help='MLflow run / checkpoint name')
    train.add_argument('--epochs', type=int, help='override config epochs')
    train.add_argument('--lr', type=float, help='override config lr')
    train.add_argument('--batch-size', type=int, help='override config batch_size')
    train.add_argument('--num-workers', type=int, help='override config num_workers')
    train.add_argument('--encoder-checkpoint',
                       help='colorization / captioning: Task 1 classifier to take the encoder from')
    train.add_argument('--limit-batches', type=int,
                       help='only run N batches per epoch (quick smoke test)')
    train.set_defaults(func=cmd_train)

    tune = sub.add_parser('tune', help='grid / random hyperparameter search')
    tune.add_argument('--task', required=True, choices=['classification'])
    tune.add_argument('--config', required=True, help='e.g. configs/tune_scratch.yaml')
    tune.add_argument('--method', default='both', choices=['grid', 'random', 'both'])
    tune.add_argument('--epochs', type=int, help='override epochs for every trial')
    tune.add_argument('--num-workers', type=int)
    tune.add_argument('--limit-batches', type=int,
                      help='only run N batches per epoch (quick smoke test)')
    tune.set_defaults(func=cmd_tune)

    evaluate = sub.add_parser('evaluate', help='final metrics on the test set')
    evaluate.add_argument('--task', required=True, choices=TASKS)
    evaluate.add_argument('--checkpoint', required=True, nargs='+',
                          help='classification: 2+ checkpoints are averaged (ensemble)')
    evaluate.add_argument('--tta', action='store_true',
                          help='classification: average original + mirrored image')
    evaluate.add_argument('--split', default='test', choices=['val', 'test'],
                          help='colorization / captioning')
    evaluate.add_argument('--beam-size', type=int, default=3, help='captioning')
    evaluate.add_argument('--name', help='output file name (default: checkpoint name)')
    evaluate.add_argument('--limit-batches', type=int)
    evaluate.set_defaults(func=cmd_evaluate)

    compare = sub.add_parser('compare', help='table of all evaluated models (val + test metrics)')
    compare.add_argument('--task', required=True, choices=['classification'])
    compare.set_defaults(func=cmd_compare)

    explain = sub.add_parser('explain', help='Grad-CAM heatmaps (correct vs wrong, model comparison)')
    explain.add_argument('--task', required=True, choices=['classification'])
    explain.add_argument('--checkpoint', required=True, nargs='+',
                         help='one or more checkpoints; 2+ also makes a side-by-side comparison')
    explain.add_argument('--split', default='val', choices=['val', 'test'])
    explain.add_argument('--n', type=int, default=6, help='images per group')
    explain.add_argument('--seed', type=int, default=0, help='which images get picked')
    explain.set_defaults(func=cmd_explain)

    analyze = sub.add_parser('analyze', help='why each model scores what it scores '
                                             '(error types, baselines, speed)')
    analyze.add_argument('--task', required=True, choices=TASKS)
    analyze.add_argument('--checkpoint', required=True, nargs='+', help='models to compare')
    analyze.add_argument('--num-workers', type=int, default=2, help='use 0 on Windows')
    analyze.add_argument('--limit-batches', type=int, help='quick smoke test')
    analyze.set_defaults(func=cmd_analyze)

    predict = sub.add_parser('predict', help='run a trained model on one image')
    predict.add_argument('--task', required=True, choices=TASKS)
    predict.add_argument('--image', required=True)
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--top-k', type=int, default=5, help='classification')
    predict.add_argument('--beam-size', type=int, default=3, help='captioning')
    predict.add_argument('--output', help='colorization: where to save the colorized image')
    predict.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
