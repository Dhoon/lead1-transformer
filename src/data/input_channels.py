"""Day Token 입력 채널: 전력값(meter) + 비교 채널 5개. 채널마다 24개 값이라 6채널이면 하루 144개다.

모두 `log1p(meter_reading)`의 차이이고, 하루씩 자르기 전에 건물별 전체 시계열에서 계산한다 (자정 경계 처리).
레이블은 쓰지 않는다. 미래 시점과 1년 전체 통계를 쓰는 오프라인 탐지용이다. 결측은 빼고 계산하며,
현재 값이나 비교할 값이 없으면 편차 0으로 둔다.
"""
from __future__ import annotations

import warnings

import numpy as np

HOURS = 24
WEEK = 168
CLIP = 10.0  # 학습 Fold 표준편차로 나눈 뒤 자르는 범위

# meter는 LogStandardizer가 만든 기존 입력이고 항상 첫 채널이다.
DEVIATIONS = {
    "building_dev": "건물 1년 중앙값 대비 (건물 표준편차 + 0.05로 나눔)",
    "week_dev": "앞뒤 1~4주 같은 요일·시각의 중앙값 대비",
    "local_dev": "앞뒤 12시간(현재 제외) 중앙값 대비",
    "prev_diff": "x(t) - x(t-1)",
    "next_diff": "x(t) - x(t+1)",
}


def check_channels(channels: list[str]) -> list[str]:
    channels = list(channels)
    if not channels or channels[0] != "meter":
        raise ValueError("data.input_channels의 첫 채널은 meter여야 한다.")
    if len(set(channels)) != len(channels) or not set(channels[1:]) <= set(DEVIATIONS):
        raise ValueError(f"data.input_channels: meter + {list(DEVIATIONS)} 중 중복 없이 고른다. 받은 값: {channels}")
    return channels


def _shift(x: np.ndarray, s: int) -> np.ndarray:
    """`out[:, t] = x[:, t - s]`. 시계열 밖은 nan."""
    out = np.full_like(x, np.nan)
    if abs(s) >= x.shape[1]:
        return out
    if s > 0:
        out[:, s:] = x[:, :-s]
    else:
        out[:, :s] = x[:, -s:]
    return out


def _median_of_shifts(x: np.ndarray, shifts: list[int]) -> np.ndarray:
    # 건물별로 계산해 메모리를 아낀다.
    return np.concatenate([np.nanmedian(np.stack([_shift(row[None], s) for s in shifts]), axis=0) for row in x])


def deviation(values: np.ndarray, name: str) -> np.ndarray:
    """values: `[nb, n_days, 24]` raw 값(결측 nan) -> 같은 모양의 편차 (비교 불가면 0)."""
    x = np.log1p(np.clip(values.reshape(len(values), -1), 0, None)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 전부 결측인 구간
        if name == "building_dev":
            out = (x - np.nanmedian(x, axis=1, keepdims=True)) / (np.nanstd(x, axis=1, keepdims=True) + 0.05)
        elif name == "week_dev":
            out = x - _median_of_shifts(x, [WEEK * w for w in (-4, -3, -2, -1, 1, 2, 3, 4)])
        elif name == "local_dev":
            out = x - _median_of_shifts(x, [s for s in range(-12, 13) if s])
        elif name == "prev_diff":
            out = x - _shift(x, 1)
        elif name == "next_diff":
            out = x - _shift(x, -1)
        else:
            raise ValueError(f"unknown channel {name}")
    return np.nan_to_num(out, nan=0.0).reshape(values.shape).astype(np.float32)


def add_channels(
    meter: np.ndarray, values: np.ndarray, channels: list[str], train_idx: np.ndarray, observed: np.ndarray,
    scale: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """meter: 정규화된 전력값 `[nb, n_days, 24]` -> `[nb, n_days, 24×C]` (채널 순서대로 24개씩), 채널별 scale.

    편차는 학습 Fold 관측값의 표준편차로 나누고 ±CLIP에서 자른다. scale을 주면 새로 추정하지 않는다.
    """
    channels = check_channels(channels)
    parts, used = [meter], {}
    for name in channels[1:]:
        dev = deviation(values, name)
        used[name] = scale[name] if scale is not None else float(dev[train_idx][observed[train_idx]].std() + 1e-6)
        parts.append(np.clip(dev / used[name], -CLIP, CLIP))
    return np.concatenate(parts, axis=-1).astype(np.float32), used
