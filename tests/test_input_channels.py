"""data.input_channels: Day Token 입력 24 -> 24×C."""
import numpy as np
import pytest
import torch

from src.data.dataset import WindowDataset, collate_windows
from src.data.input_channels import CLIP, DEVIATIONS, add_channels, check_channels, deviation
from src.models.dual_context import DualContextTransformer
from tests.conftest import small_cfg

ALL = ["meter", *DEVIATIONS]


def _spike(day=30, hour=0):
    v = np.full((1, 70, 24), 20.0, dtype=np.float32)
    v[0, day, hour] = 200.0
    return v


def test_spike_deviations_cross_midnight():
    v, jump = _spike(), np.log1p(200.0) - np.log1p(20.0)
    for name in ("week_dev", "local_dev", "prev_diff", "next_diff"):
        assert deviation(v, name)[0, 30, 0] == pytest.approx(jump, abs=1e-4)
    assert deviation(v, "next_diff")[0, 29, 23] == pytest.approx(-jump, abs=1e-4)  # 전날 23시 vs 0시
    assert deviation(v, "prev_diff")[0, 30, 1] == pytest.approx(-jump, abs=1e-4)
    assert deviation(v, "week_dev")[0, 37, 0] == pytest.approx(0, abs=1e-4)  # 중앙값이라 1주 뒤는 영향 없음


def test_missing_is_ignored_and_zero():
    v = _spike()
    v[0, 30, 1] = np.nan
    v[0, 40:45] = np.nan
    for name in DEVIATIONS:
        d = deviation(v, name)
        assert np.isfinite(d).all() and (d[np.isnan(v)] == 0).all()
    assert deviation(v, "next_diff")[0, 30, 0] == 0  # 비교할 다음 시간이 결측
    assert (deviation(np.full((1, 70, 24), np.nan, dtype=np.float32), "building_dev") == 0).all()


def test_scale_uses_train_buildings_only_and_layout():
    rng = np.random.default_rng(0)
    v = rng.gamma(2.0, 50.0, size=(4, 70, 24)).astype(np.float32)
    meter, obs, tr = rng.normal(size=v.shape).astype(np.float32), np.ones(v.shape, bool), np.array([0, 1])
    x, scale = add_channels(meter, v, ALL, tr, obs)
    assert x.shape == (4, 70, 144) and x.dtype == np.float32 and np.abs(x[..., 24:]).max() <= CLIP
    assert np.array_equal(x[..., :24], meter)
    k = ALL.index("prev_diff")
    expect = np.clip(deviation(v, "prev_diff") / scale["prev_diff"], -CLIP, CLIP)
    assert np.allclose(x[..., 24 * k : 24 * (k + 1)], expect)
    v2 = v.copy()
    v2[3] *= rng.gamma(1.0, 9.0, size=v2[3].shape)  # 검증 건물 값은 scale에 영향이 없다
    assert add_channels(meter, v2, ALL, tr, obs)[1] == scale
    assert np.array_equal(add_channels(meter, v, ALL, tr, obs, scale)[0], x)


def test_bad_channels_rejected():
    for bad in ([], ["week_dev"], ["meter", "nope"], ["meter", "week_dev", "week_dev"]):
        with pytest.raises(ValueError):
            check_channels(bad)


def test_model_uses_every_channel():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 12, 144)).astype(np.float32)
    ds = WindowDataset(x, np.array([0, 1]), np.array([[0, 2, 3], [1, 2, -1]]), np.array([[0, 3], [1, -1]]), np.ones((4, 12, 24), bool))
    model = DualContextTransformer(small_cfg(input_channels=6)).eval()
    keys = ("target_daily", "zone_daily", "zone_mask", "type_daily", "type_mask")
    run = lambda: model(**{k: v for k, v in collate_windows([ds[(0, 0, 10)], ds[(1, 0, 10)]]).items() if k in keys})
    base = run()
    assert base.shape == (2, 10, 24)
    for c in range(6):
        ds.x[0, :, 24 * c] += 1.0
        assert not torch.allclose(run(), base)
        ds.x[0, :, 24 * c] -= 1.0
