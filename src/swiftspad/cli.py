"""Command-line interface: ``swiftspad <command> ...`` (or ``python -m swiftspad <command> ...``)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def _cmd_train(args) -> None:
    from .config import load_config
    from .train import train

    summary = train(load_config(args.config, args.overrides), run_dir=args.run_dir)
    print(json.dumps(summary, indent=2))


def _cmd_eval(args) -> None:
    from .evaluate import evaluate_checkpoint

    metrics = evaluate_checkpoint(args.checkpoint, args.config, args.overrides, split=args.split, device=args.device,
                                  batch_size=args.batch_size, save_dir=args.save_images,
                                  display_gamma=args.display_gamma)
    print(json.dumps(metrics, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


def _cmd_predict(args) -> None:
    from .evaluate import load_model, predict_files
    from .utils import resolve_device

    device = resolve_device(args.device)
    model = load_model(args.checkpoint, args.config, args.overrides, device=device)
    written = predict_files(model, args.input, args.output_dir, device=device, start=args.start,
                            window_step=args.window_step, display_gamma=args.display_gamma, key=args.key,
                            save_npy=args.save_npy)
    print(f"wrote {len(written)} image(s) to {args.output_dir}")


def _cmd_sweep(args) -> None:
    from .sweep import run_sweep

    run_sweep(args.sweep, args.overrides, dry_run=args.dry_run, use_subprocess=args.subprocess,
              skip_existing=not args.rerun)


def _cmd_flops(args) -> None:
    from .config import load_config
    from .flops import format_complexity, model_complexity
    from .model import build_model

    model = build_model(load_config(args.config, args.overrides))
    height, width = args.size
    print(format_complexity(model_complexity(model, height, width)))


def _cmd_convert(args) -> None:
    import torch

    from .compat import convert_legacy_state_dict, extract_state_dict, torch_load

    state_dict, _ = extract_state_dict(torch_load(args.input))
    new_state, info = convert_legacy_state_dict(state_dict, keep_backbone=not args.frontend_only)
    config = {k: info[k] for k in ("frontend", "backbone") if info[k] is not None}
    torch.save({"model": new_state, "config": config, "converted_from": args.input}, args.output)
    print(f"wrote {args.output} with {len(new_state)} tensors")
    print("inferred config:", json.dumps(config, indent=2))
    if info["frontend"] is None:
        print("note: no SwiftSPAD frontend weights were found; set the frontend in your config")
    if info["dropped"]:
        print(f"dropped {len(info['dropped'])} tensors that do not belong to this library "
              f"(first: {info['dropped'][0]}); use init.frontend_only to reuse just the frontend")


def _cmd_list(args) -> None:
    from . import BACKBONES, DATASETS, FRONTENDS

    for title, registry in (("frontends", FRONTENDS), ("backbones", BACKBONES), ("datasets", DATASETS)):
        print(f"{title}: {registry.describe()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="swiftspad", description="SwiftSPAD frontend + pluggable backbones for SPAD restoration")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_overrides(p):
        p.add_argument("overrides", nargs="*", help="config overrides such as train.epochs=10 frontend.channels=8")

    p = sub.add_parser("train", help="train a model")
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--run-dir", default=None, help="output folder (default: <output_dir>/<experiment>_<time>)")
    add_overrides(p)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("eval", help="evaluate a checkpoint (PSNR/SSIM)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("-c", "--config", default=None, help="default: the config stored in the checkpoint")
    p.add_argument("--split", default="val", help="data section to evaluate on (default: val)")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--save-images", default=None, help="folder for the predicted images")
    p.add_argument("--display-gamma", type=float, default=1.0, help="gamma for saved images (2.2 for linear outputs)")
    p.add_argument("--output", default=None, help="write the metrics to this JSON file")
    add_overrides(p)
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("predict", help="reconstruct images from .npy/.npz binary frame stacks")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("-i", "--input", nargs="+", required=True, help=".npy or .npz files with (T, H, W) stacks")
    p.add_argument("-o", "--output-dir", required=True)
    p.add_argument("-c", "--config", default=None)
    p.add_argument("--start", type=int, default=0, help="first frame of the window")
    p.add_argument("--window-step", type=int, default=0, help="slide the window by this many frames (0: one window)")
    p.add_argument("--display-gamma", type=float, default=1.0)
    p.add_argument("--key", default="spad", help="array name inside .npz files")
    p.add_argument("--save-npy", action="store_true", help="also save the raw float output")
    p.add_argument("--device", default="auto")
    add_overrides(p)
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("sweep", help="run a grid of experiments")
    p.add_argument("sweep", help="sweep YAML file")
    p.add_argument("--dry-run", action="store_true", help="list the runs without training")
    p.add_argument("--subprocess", action="store_true", help="run each experiment in its own process")
    p.add_argument("--rerun", action="store_true", help="also rerun finished runs")
    add_overrides(p)
    p.set_defaults(func=_cmd_sweep)

    p = sub.add_parser("flops", help="count MACs and parameters")
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--size", type=int, nargs=2, default=(256, 256), metavar=("H", "W"))
    add_overrides(p)
    p.set_defaults(func=_cmd_flops)

    p = sub.add_parser("convert", help="convert a checkpoint of the original code")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--frontend-only", action="store_true", help="keep only the frontend weights")
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("list", help="list registered frontends, backbones and datasets")
    p.set_defaults(func=_cmd_list)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
