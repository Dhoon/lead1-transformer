"""학습 루프를 2 epoch 끝까지 돌리고 threshold_curve까지 확인한다 (합성 데이터, CPU)."""
import json

import pytest
import yaml

from src.data.lead_loader import grid_from_frame, save_grid
from src.eval.threshold_curve import main as threshold_main
from src.train.train_supervised import main as train_main
from tests.conftest import make_frame


@pytest.mark.parametrize("config", ["dh_peeronly", "dh_peeronly_ch6", "v3_pm_peeronly_ch6", "dh_ch7_nogap", "dh_ch7_nogap_conv", "dh_ch5_nogap_conv", "dh_past6_conv"])
def test_two_epochs_end_to_end(tmp_path, config):
    save_grid(grid_from_frame(*make_frame(n_buildings=10, n_days=60)), tmp_path / "grid_train.npz")
    with open(f"configs/{config}.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update(device="cpu", output_dir=str(tmp_path / "run"))
    cfg["data"].update(raw_dir=str(tmp_path), cache_dir=str(tmp_path))
    cfg["model"].update(d_model=16, n_heads=2, head_dim=8, d_ff=16)
    cfg["train"].update(epochs=2, samples_per_epoch=64, max_window_days=8)
    cfg["eval"]["window_days"] = [8, 1]
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    train_main(["--config", str(path), "--fold", "1"])
    out = tmp_path / "run" / "fold1"
    history = json.loads((out / "metrics.json").read_text())
    assert [h["epoch"] for h in history] == [0, 1]
    holdout = cfg["cv"].get("date_holdout", False)
    assert ("T=8_seen_dates" in history[-1]) == holdout
    total = history[-1]["T=8"]["n"] + (history[-1]["T=8_seen_dates"]["n"] if holdout else 0)
    threshold_main([str(out / "last.pt"), "--window", "8", "--device", "cpu"])
    curve = json.loads((out / "last.threshold_T8.json").read_text())
    assert curve["pr_auc"] == pytest.approx(history[-1]["T=8"]["pr_auc"], abs=1e-4)  # 같은 날짜만 채점
    assert curve["pr_auc_core"] == pytest.approx(history[-1]["T=8"]["pr_auc_core"], abs=1e-4)
    assert total > history[-1]["T=8"]["n"] or not holdout


def test_stop_after_epochs_keeps_the_schedule(tmp_path):
    """1 epoch에서 멈춘 결과가 2 epoch 학습의 첫 epoch와 같다 (학습률이 빨리 떨어지지 않는다)."""
    save_grid(grid_from_frame(*make_frame(n_buildings=10, n_days=60)), tmp_path / "grid_train.npz")
    histories = []
    for stop in (None, 1):
        with open("configs/dh_ch5_nogap_conv.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg.update(device="cpu", output_dir=str(tmp_path / f"run{stop}"))
        cfg["data"].update(raw_dir=str(tmp_path), cache_dir=str(tmp_path))
        cfg["model"].update(d_model=16, n_heads=2, head_dim=8, d_ff=16)
        cfg["train"].update(epochs=2, stop_after_epochs=stop, samples_per_epoch=64, max_window_days=8)
        cfg["eval"]["window_days"] = [8]
        path = tmp_path / f"cfg{stop}.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        train_main(["--config", str(path), "--fold", "1"])
        histories.append(json.loads((tmp_path / f"run{stop}" / "fold1" / "metrics.json").read_text()))
    assert len(histories[0]) == 2 and len(histories[1]) == 1
    assert histories[1][0]["T=8"] == histories[0][0]["T=8"]


def test_train_seed_changes_training_but_not_the_fold(tmp_path):
    from src.models.dual_context import ModelConfig
    from src.train.train_supervised import prepare
    save_grid(grid_from_frame(*make_frame(n_buildings=10, n_days=60)), tmp_path / "grid_train.npz")
    results, folds = [], []
    for name in ("dh_past6_conv", "dh_past6_conv_s2"):
        with open(f"configs/{name}.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg.update(device="cpu", output_dir=str(tmp_path / name))
        cfg["data"].update(raw_dir=str(tmp_path), cache_dir=str(tmp_path))
        cfg["model"].update(d_model=16, n_heads=2, head_dim=8, d_ff=16)
        cfg["train"].update(epochs=1, samples_per_epoch=64, max_window_days=8)
        cfg["eval"]["window_days"] = [8]
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        folds.append(prepare(cfg, 1, ModelConfig.from_dict({**cfg["model"], "input_channels": 6}))[4].tolist())
        train_main(["--config", str(path), "--fold", "1"])
        results.append(json.loads((tmp_path / name / "fold1" / "metrics.json").read_text())[0]["T=8"])
    assert folds[0] == folds[1] and results[0]["n"] == results[1]["n"]
    assert results[0]["pr_auc"] != results[1]["pr_auc"]
