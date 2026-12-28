"""시간별 Conv 경로, 결측 옆 레이블 제외, 주 지표 채점 대상."""
import numpy as np
import torch
import yaml

from src.data.lead_loader import grid_from_frame, save_grid
from src.eval.metrics import core_hours, gap_adjacent
from src.models.dual_context import DualContextTransformer, ModelConfig
from src.models.hourly_conv import HourlyConvPath
from src.train.train_supervised import prepare
from tests.conftest import make_frame, random_batch, small_cfg


def test_starts_identical_to_model_without_conv():
    torch.manual_seed(0)
    a = DualContextTransformer(small_cfg()).eval()
    torch.manual_seed(0)
    b = DualContextTransformer(small_cfg(hourly_conv_channels=8)).eval()
    batch = random_batch()
    assert torch.equal(a(**batch), b(**batch))
    b(**batch).sum().backward()
    assert b.hourly_conv.net[-1].weight.grad.abs().sum() > 0


def test_receptive_field_crosses_midnight_with_right_layout():
    torch.manual_seed(0)
    conv = HourlyConvPath(in_channels=3, hidden=8, kernel=7, dropout=0.0).eval()
    torch.nn.init.normal_(conv.net[-1].weight)
    x = torch.randn(1, 4, 72)
    y = x.clone()
    y[0, 1, 24 * 2 + 23] += 5.0  # 채널 2, 둘째 날 23시
    changed = ((conv(y) - conv(x)).abs().reshape(-1) > 1e-6).nonzero().flatten().tolist()
    assert changed == list(range(47 - 6, 47 + 7))


def test_gap_adjacent_and_core_hours():
    v = np.full((1, 3, 24), 20.0)
    v[0, 1, 0] = np.nan  # 자정: 전날 23시와 당일 1시가 결측 옆
    v[0, 2, 10] = 1.0
    adj = gap_adjacent(~np.isnan(v))
    assert sorted(map(tuple, np.argwhere(adj))) == [(0, 0, 23), (0, 1, 1)]
    core = core_hours(v)
    assert not core[0, 0, 23] and not core[0, 1, 1] and not core[0, 2, 10] and core.sum() == 72 - 3


def test_labels_next_to_gaps_are_not_trained(tmp_path):
    save_grid(grid_from_frame(*make_frame(n_buildings=10, n_days=60)), tmp_path / "grid_train.npz")
    masks = {}
    for name in ("dh_peeronly_ch7_zero", "dh_ch7_nogap"):
        with open(f"configs/{name}.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["data"].update(raw_dir=str(tmp_path), cache_dir=str(tmp_path))
        grid, ds, _, _, _ = prepare(cfg, 1, ModelConfig.from_dict({**cfg["model"], "input_channels": 7}))
        masks[name] = ds.label_mask
    adj = gap_adjacent(grid.observed)
    assert (masks["dh_peeronly_ch7_zero"] & adj).any()
    assert np.array_equal(masks["dh_ch7_nogap"], masks["dh_peeronly_ch7_zero"] & ~adj)
