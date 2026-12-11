"""End-to-end runs on a few toy images (CPU, seconds)."""
import csv
import json

import numpy as np
import pytest
import yaml

from swiftspad.cli import main
from swiftspad.config import save_config
from swiftspad.evaluate import evaluate_checkpoint, load_model, predict_files
from swiftspad.sweep import run_sweep
from swiftspad.train import train


def test_train_evaluate_predict(toy_root, tmp_path, make_small_config):
    cfg = make_small_config(toy_root, tmp_path)
    summary = train(cfg, run_dir=str(tmp_path / "run"))
    run = tmp_path / "run"
    for name in ("config.yaml", "log.csv", "log.txt", "best.pth", "last.pth", "metrics.json"):
        assert (run / name).exists(), name
    assert (run / "samples" / "epoch_0001.png").exists()
    assert np.isfinite(summary["best_psnr"]) and summary["best_epoch"] in (1, 2)
    with open(run / "log.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and "val_psnr" in rows[0]

    # Validation data are deterministic, so evaluating the best checkpoint repeats the logged number.
    metrics = evaluate_checkpoint(str(run / "best.pth"), device="cpu", save_dir=str(tmp_path / "pred"))
    assert metrics["psnr"] == pytest.approx(summary["best_psnr"], abs=1e-6)
    assert metrics["num_images"] == 6 and len(list((tmp_path / "pred").glob("*.png"))) == 6

    model = load_model(str(run / "best.pth"))
    stack = (np.random.default_rng(0).random((20, 32, 32)) < 0.3).astype(np.uint8)
    np.save(tmp_path / "stack.npy", stack)
    written = predict_files(model, [str(tmp_path / "stack.npy")], str(tmp_path / "out"), window_step=4)
    assert len(written) == 4  # windows starting at frames 0, 4, 8, 12


def test_sweep_and_resume(toy_root, tmp_path, make_small_config):
    base = make_small_config(toy_root, tmp_path, **{"train.epochs": 1})
    save_config(base, str(tmp_path / "base.yaml"))
    sweep = {"base": "base.yaml", "name": "mini", "grid": {"frontend.type": ["mean", "swiftspad"], "seed": [0, 1]},
             "short_names": {"frontend.type": "fe"}}
    (tmp_path / "sweep.yaml").write_text(yaml.safe_dump(sweep))
    results = run_sweep(str(tmp_path / "sweep.yaml"))
    assert len(results) == 4
    out = tmp_path / "experiments" / "mini"
    assert (out / "fe-mean_seed-0" / "metrics.json").exists()
    with open(out / "aggregate.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["frontend.type"] for r in rows] == ["mean", "swiftspad"] and all(r["runs"] == "2" for r in rows)
    first = json.loads((out / "fe-mean_seed-0" / "metrics.json").read_text())
    again = run_sweep(str(tmp_path / "sweep.yaml"))  # finished runs are skipped
    assert again[0]["metrics"] == first


def test_command_line(toy_root, tmp_path, make_small_config, capsys):
    cfg = make_small_config(toy_root, tmp_path)
    save_config(cfg, str(tmp_path / "cfg.yaml"))
    main(["train", "-c", str(tmp_path / "cfg.yaml"), "--run-dir", str(tmp_path / "cli_run"), "train.epochs=1"])
    main(["eval", "--checkpoint", str(tmp_path / "cli_run" / "best.pth"), "--device", "cpu"])
    main(["flops", "-c", str(tmp_path / "cfg.yaml"), "--size", "32", "32"])
    main(["list"])
    output = capsys.readouterr().out
    assert '"psnr"' in output and "GFLOPs" in output and "moving_crops" in output
