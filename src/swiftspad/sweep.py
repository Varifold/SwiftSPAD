"""Grid sweeps over config values (a port of the original ``orchestrator.py``).

A sweep file looks like this::

    base: ../imnet_unet.yaml        # config every run starts from (relative to this file)
    name: table4_channels           # runs go to <output_dir>/<name>/<run name>
    set:                            # optional overrides applied to every run
      train.epochs: 100
    grid:                           # every combination becomes one run
      frontend.type: [mean, swiftspad]
      frontend.channels: [1, 2, 4, 8, 16]
      seed: [0, 1, 2]
    short_names:                    # optional abbreviations used in run names
      frontend.type: fe
      frontend.channels: C

Finished runs (those with a ``metrics.json``) are skipped when the sweep is started again, so an interrupted
sweep can simply be restarted. ``summary.csv`` lists every run and ``aggregate.csv`` gives the mean and standard
deviation over seeds.
"""
from __future__ import annotations

import csv
import itertools
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

from .config import apply_overrides, load_config, save_config, set_dotted


def _slug(value: Any) -> str:
    text = str(value)
    if ":" in text or "/" in text:  # import or file path: keep the last part
        text = re.split(r"[:/\\]", text)[-1]
    return re.sub(r"[^A-Za-z0-9.+-]+", "", text) or "x"


def expand_sweep(path: str, extra_overrides: Optional[Iterable[str]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Return the sweep name and one entry per run: ``{"name", "values", "config", "run_dir"}``."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}
    if "base" not in spec or "grid" not in spec:
        raise ValueError(f"{path}: a sweep file needs 'base' and 'grid'")
    name = spec.get("name") or path.stem
    grid: Dict[str, List[Any]] = {k: (v if isinstance(v, list) else [v]) for k, v in spec["grid"].items()}
    short = spec.get("short_names") or {}
    fixed = spec.get("set") or {}

    runs = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        cfg = load_config(str(path.parent / spec["base"]))
        for key, value in fixed.items():
            set_dotted(cfg, key, value)
        apply_overrides(cfg, extra_overrides)
        combo = dict(zip(keys, values))
        for key, value in combo.items():
            set_dotted(cfg, key, value)
        run_name = "_".join(f"{short.get(k, k.split('.')[-1])}-{_slug(v)}" for k, v in combo.items())
        cfg["experiment"] = f"{name}_{run_name}"
        run_dir = Path(cfg.get("output_dir", "experiments")) / name / run_name
        runs.append({"name": run_name, "values": combo, "config": cfg, "run_dir": run_dir})
    return name, runs


def _run_subprocess(cfg: Dict[str, Any], run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "sweep_config.yaml"
    save_config(cfg, str(cfg_path))
    subprocess.run([sys.executable, "-m", "swiftspad", "train", "--config", str(cfg_path), "--run-dir", str(run_dir)],
                   check=True)


def run_sweep(path: str, extra_overrides: Optional[Iterable[str]] = None, dry_run: bool = False,
              use_subprocess: bool = False, skip_existing: bool = True) -> List[Dict[str, Any]]:
    """Run every combination of the grid one after another and write ``summary.csv`` and ``aggregate.csv``."""
    name, runs = expand_sweep(path, extra_overrides)
    print(f"sweep '{name}': {len(runs)} runs")
    results = []
    for i, run in enumerate(runs, 1):
        metrics_path = run["run_dir"] / "metrics.json"
        print(f"[{i}/{len(runs)}] {run['name']} -> {run['run_dir']}")
        if dry_run:
            continue
        if skip_existing and metrics_path.exists():
            print("  already finished, skipping")
        elif use_subprocess:
            _run_subprocess(run["config"], run["run_dir"])
        else:
            from .train import train

            train(run["config"], run_dir=str(run["run_dir"]))
        with open(metrics_path, "r", encoding="utf-8") as f:
            results.append({**run, "metrics": json.load(f)})
    if results:
        write_summary(results, results[0]["run_dir"].parent)
    return results


def write_summary(results: List[Dict[str, Any]], out_dir: Path) -> None:
    keys = list(results[0]["values"])
    metric_keys = ["best_psnr", "best_ssim", "best_epoch"]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run"] + keys + metric_keys)
        for r in results:
            writer.writerow([r["name"]] + [r["values"][k] for k in keys] + [r["metrics"].get(m) for m in metric_keys])

    group_keys = [k for k in keys if k != "seed"]
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for r in results:
        groups.setdefault(tuple(r["values"][k] for k in group_keys), []).append(r["metrics"])
    with open(out_dir / "aggregate.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(group_keys + ["runs", "psnr_mean", "psnr_std", "ssim_mean", "ssim_std"])
        lines = []
        for values, metrics in groups.items():
            stats = []
            for m in ("best_psnr", "best_ssim"):
                xs = [x[m] for x in metrics if x.get(m) is not None]
                stats += [statistics.mean(xs) if xs else None, statistics.stdev(xs) if len(xs) > 1 else 0.0 if xs else None]
            writer.writerow(list(values) + [len(metrics)] + stats)
            lines.append((values, len(metrics), stats))
    print(f"summary written to {out_dir / 'summary.csv'} and {out_dir / 'aggregate.csv'}")
    for values, n, (pm, ps, sm, ss) in lines:
        label = ", ".join(f"{k}={v}" for k, v in zip(group_keys, values)) or "all"
        if pm is not None:
            print(f"  {label}: PSNR {pm:.2f} +- {ps:.2f} dB, SSIM {sm:.3f} +- {ss:.3f} ({n} runs)")
