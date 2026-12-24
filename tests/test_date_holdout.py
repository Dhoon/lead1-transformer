"""cv.date_holdout: 검증 건물 x 검증 날짜만 채점하고, 그 날짜 ± gap의 레이블은 학습에 쓰지 않는다."""
import numpy as np
import pytest

from src.data.lead_loader import grid_from_frame, save_grid
from src.data.splits import date_holdout, date_masks
from src.models.dual_context import ModelConfig
from src.train.train_supervised import prepare
from tests.conftest import make_frame


def test_blocks_cover_year_once_with_gap():
    cover = np.zeros(366, int)
    for k in range(5):
        tr, ev = date_holdout(366, k, 5, 7)
        cover += ev
        assert not (tr & ev).any()
        d = np.flatnonzero(ev)
        assert np.abs(np.flatnonzero(tr)[:, None] - d[None]).min() == 8
    assert (cover == 1).all()
    with pytest.raises(ValueError):
        date_holdout(366, -1, 5)


def test_off_is_previous_behaviour():
    tr, ev = date_masks({"n_splits": 5}, 0, 30)
    assert tr.all() and ev.all()


def test_prepare_hides_heldout_labels_only(tmp_path):
    save_grid(grid_from_frame(*make_frame(n_buildings=6, n_days=40)), tmp_path / "grid_train.npz")
    cfg = {
        "seed": 0, "cv": {"n_splits": 3, "date_holdout": True, "date_gap_days": 2},
        "data": {"raw_dir": str(tmp_path), "cache_dir": str(tmp_path), "missing_value_strategy": "zero_fill",
                 "missing_reading_loss_policy": "include"},
        "eval": {"peer_pool": "train_only"},
    }
    grid, ds, _, _, eval_idx = prepare(cfg, 1, ModelConfig())
    tr, _ = date_masks(cfg["cv"], 1, grid.n_days)
    assert not ds.label_mask[:, ~tr].any() and not ds.label_mask[eval_idx].any()
    train_idx = ds.targets
    assert np.array_equal(ds.label_mask[train_idx][:, tr], grid.present[train_idx][:, tr])
    cfg["cv"]["date_holdout"] = False  # 입력값은 그대로다
    assert np.array_equal(prepare(cfg, 1, ModelConfig())[1].x, ds.x)
