"""dh_past6_conv: d일까지의 판정이 d일 이후의 값에 영향을 받지 않는다."""
import numpy as np
import pytest
import torch
import yaml

from src.data.dataset import WindowDataset, collate_windows
from src.data.input_channels import PAST_DEVIATIONS, add_channels, deviation
from src.models.dual_context import DualContextTransformer, ModelConfig, model_inputs

DAY = 40  # 이 날짜부터 값을 바꾼다


def _cfg():
    with open("configs/dh_past6_conv.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _values():
    v = np.random.default_rng(0).gamma(2.0, 50.0, size=(6, 60, 24)).astype(np.float32)
    v[1, 35, 3:9] = np.nan
    v[2, 38] = np.nan  # Peer의 하루 전체 결측
    changed = v.copy()
    changed[:, DAY:] = changed[:, DAY:] * 7 + 100
    changed[3, DAY + 1] = np.nan
    changed[1:, DAY + 5] = np.nan
    return v, changed


def test_past_mean_matches_definition():
    v = _values()[0]
    x = np.log1p(v.reshape(6, -1)).astype(np.float64)
    for name, k in (("mean12_dev_past", 12), ("mean24_dev_past", 24)):
        d = deviation(v, name).reshape(6, -1)
        for b, t in ((0, 100), (0, 5), (1, 35 * 24 + 10), (2, 39 * 24 + 2)):
            assert d[b, t] == pytest.approx(x[b, t] - np.nanmean(x[b, max(t - k, 0):t]), abs=1e-4)
        assert d[0, 0] == 0 and d[1, 35 * 24 + 4] == 0  # 과거 없음, 현재 결측
    t = 30 * 24 + 7
    past = [x[0, t - 168 * w] for w in (1, 2, 3, 4)]
    assert deviation(v, "week_dev_past").reshape(6, -1)[0, t] == pytest.approx(x[0, t] - np.median(past), abs=1e-4)


def test_past_channels_ignore_the_future():
    v, changed = _values()
    for name in (*PAST_DEVIATIONS, "prev_diff"):
        a, b = deviation(v, name), deviation(changed, name)
        assert np.array_equal(a[:, :DAY], b[:, :DAY]) and not np.array_equal(a, b)


@pytest.mark.parametrize("past_only", [True, False])
def test_model_ignores_future_days(past_only):
    cfg = _cfg()
    m = dict(cfg["model"], d_model=16, n_heads=2, head_dim=8, d_ff=16, input_channels=6)
    if not past_only:  # 막지 않으면 실제로 미래가 새는지 확인 (테스트가 헐겁지 않은지)
        m.update(cross_attention_temporal_mask="none")
    torch.manual_seed(0)
    model = DualContextTransformer(ModelConfig.from_dict(m)).eval()
    torch.nn.init.normal_(model.hourly_conv.net[-1].weight)
    groups = np.array([[0, 1, 2, 3], [4, 5, 1, 2]])
    out, scale = [], None
    for v in _values():
        obs = ~np.isnan(v)
        meter = np.log1p(np.nan_to_num(v)) - 4
        x, scale = add_channels(meter, v, cfg["data"]["input_channels"], np.arange(4), obs, scale)
        ds = WindowDataset(x, np.array([0, 4]), groups, groups, obs, mask_missing_peers=True)
        batch = collate_windows([ds[(i, 30, 20)] for i in range(2)])
        with torch.no_grad():
            out.append(model(**model_inputs(batch)))
    before = DAY - 30
    assert not torch.allclose(out[0][:, before:], out[1][:, before:])
    assert torch.allclose(out[0][:, :before], out[1][:, :before], atol=1e-5) == past_only


def test_causal_conv_sees_only_past_12_hours():
    from src.models.hourly_conv import HourlyConvPath
    torch.manual_seed(0)
    conv = HourlyConvPath(2, 8, kernel=7, dropout=0.0, causal=True).eval()
    torch.nn.init.normal_(conv.net[-1].weight)
    x = torch.randn(1, 4, 48)
    y = x.clone()
    y[0, 1, 5] += 5.0  # 둘째 날 5시 = 29
    changed = ((conv(y) - conv(x)).abs().reshape(-1) > 1e-6).nonzero().flatten().tolist()
    assert changed == list(range(29, 29 + 13))
