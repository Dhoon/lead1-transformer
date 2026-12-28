"""학습 루프를 2 epoch 끝까지 돌리고 threshold_curve까지 확인한다 (합성 데이터, CPU)."""
import json

import pytest
import yaml

from src.data.lead_loader import grid_from_frame, save_grid
from src.eval.threshold_curve import main as threshold_main
from src.train.train_supervised import main as train_main
from tests.conftest import make_frame


@pytest.mark.parametrize("config", ["dh_peeronly", "dh_peeronly_ch6", "v3_pm_peeronly_ch6", "dh_ch7_nogap", "dh_ch7_nogap_conv"])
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
