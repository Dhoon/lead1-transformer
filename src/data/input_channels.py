"""Day Token 입력 채널: 전력값(meter) + 비교 채널 5개 + 결측 여부(missing). 채널마다 24개 값이라 7채널이면 하루 168개다.

모두 `log1p(meter_reading)`의 차이이고, 하루씩 자르기 전에 건물별 전체 시계열에서 계산한다 (자정 경계 처리).
레이블은 쓰지 않는다. DEVIATIONS는 미래 시점과 1년 전체 통계도 쓰는 오프라인 탐지용이고(prev_diff 제외), PAST_DEVIATIONS는 과거만 쓴다. 결측은 빼고 계산하며,
현재 값이나 비교할 값이 없으면 편차 0으로 둔다. 단, 보간(missing_value_strategy: interpolate)을 쓰면
현재 값과 앞뒤 1시간 값은 보간값을 쓴다. 비교 기준(중앙값, 표준편차)은 그때도 관측값으로만 계산한다.
"""
from __future__ import annotations

import warnings

import numpy as np

HOURS = 24
WEEK = 168
PAST_WEEK_SHIFTS = [WEEK * w for w in (1, 2, 3, 4)]  # _shift(x, s > 0) = s시간 전 값
WEEK_SHIFTS = [WEEK * w for w in (-4, -3, -2, -1, 1, 2, 3, 4)]
CLIP = 10.0  # 학습 Fold 표준편차로 나눈 뒤 자르는 범위

# meter는 LogStandardizer가 만든 기존 입력이고 항상 첫 채널이다.
DEVIATIONS = {
    "building_dev": "건물 1년 중앙값 대비 (건물 표준편차 + 0.05로 나눔)",
    "week_dev": "앞뒤 1~4주 같은 요일·시각의 중앙값 대비",
    "local_dev": "앞뒤 12시간(현재 제외) 중앙값 대비",
    "prev_diff": "x(t) - x(t-1)",
    "next_diff": "x(t) - x(t+1)",
}


# 과거만 보는 편차. 미래를 모르는 설정에서는 meter, prev_diff, missing과 이것만 쓴다.
PAST_DEVIATIONS = {
    "week_dev_past": "지난 1~4주 같은 요일·시각의 중앙값 대비",
    "mean12_dev_past": "직전 12시간(현재 제외) 평균 대비",
    "mean24_dev_past": "직전 24시간(현재 제외) 평균 대비",
}

MISSING = "missing"  # 결측이면 1, 관측이면 0 (크기 조정 없음)


def check_channels(channels: list[str]) -> list[str]:
    channels = list(channels)
    if not channels or channels[0] != "meter":
        raise ValueError("data.input_channels의 첫 채널은 meter여야 한다.")
    if len(set(channels)) != len(channels) or not set(channels[1:]) <= {*DEVIATIONS, *PAST_DEVIATIONS, MISSING}:
        raise ValueError(f"data.input_channels: meter + {[*DEVIATIONS, *PAST_DEVIATIONS, MISSING]} 중 중복 없이 고른다. 받은 값: {channels}")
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


def _past_mean(x: np.ndarray, hours: int) -> np.ndarray:
    """직전 hours시간(현재 제외)의 관측값 평균. 결측은 빼고 실제 관측 개수로 나누며, 관측이 없으면 nan."""
    obs = ~np.isnan(x)
    zero = np.zeros((len(x), 1))
    total = np.concatenate([zero, np.cumsum(np.where(obs, x, 0), axis=1, dtype=np.float64)], axis=1)
    count = np.concatenate([zero, np.cumsum(obs, axis=1)], axis=1)
    t = np.arange(x.shape[1])
    lo = np.maximum(t - hours, 0)
    n = count[:, t] - count[:, lo]
    return np.where(n > 0, (total[:, t] - total[:, lo]) / np.maximum(n, 1), np.nan)


def _log(values: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(values.reshape(len(values), -1), 0, None)).astype(np.float32)


def interpolate_missing(values: np.ndarray, max_linear_hours: int = 24) -> np.ndarray:
    """결측을 건물 자신의 관측값으로 채운다 (raw 단위, log1p에서 계산). 관측값은 그대로 둔다.

    max_linear_hours 이하이고 양쪽에 관측값이 있는 구간: 직선 보간.
    더 길거나 시계열 끝에 닿은 구간: 앞뒤 1~4주 같은 요일·시각의 중앙값, 그것도 없으면 건물 중앙값(관측이 없으면 0).
    """
    x = _log(values)
    miss = np.isnan(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 전부 결측인 구간
        week = _median_of_shifts(x, WEEK_SHIFTS)
        center = np.nan_to_num(np.nanmedian(x, axis=1, keepdims=True), nan=0.0)
    out = np.where(miss, np.where(np.isnan(week), center, week), x)
    for row, m, src in zip(out, miss, x):
        edge = np.diff(np.r_[0, m.astype(np.int8), 0])
        for i, j in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):  # 결측 구간 [i, j)
            if i > 0 and j < len(m) and j - i <= max_linear_hours:
                row[i:j] = np.interp(np.arange(i, j), [i - 1, j], [src[i - 1], src[j]])
    return np.where(np.isnan(values), np.expm1(out).reshape(values.shape), values).astype(np.float32)


def deviation(values: np.ndarray, name: str, filled: np.ndarray | None = None) -> np.ndarray:
    """values: `[nb, n_days, 24]` raw 값(결측 nan) -> 같은 모양의 편차 (비교 불가면 0).

    filled: 결측을 보간한 값. 주면 현재 값과 앞뒤 1시간 값에 쓰고, 중앙값·표준편차는 values의 관측값으로만 구한다.
    """
    x = _log(values)
    cur = x if filled is None else _log(filled)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 전부 결측인 구간
        if name == "building_dev":
            out = (cur - np.nanmedian(x, axis=1, keepdims=True)) / (np.nanstd(x, axis=1, keepdims=True) + 0.05)
        elif name == "week_dev":
            out = cur - _median_of_shifts(x, WEEK_SHIFTS)
        elif name == "week_dev_past":
            out = cur - _median_of_shifts(x, PAST_WEEK_SHIFTS)
        elif name in ("mean12_dev_past", "mean24_dev_past"):
            out = cur - _past_mean(x, 12 if name == "mean12_dev_past" else 24)
        elif name == "local_dev":
            out = cur - _median_of_shifts(x, [s for s in range(-12, 13) if s])
        elif name == "prev_diff":
            out = cur - _shift(cur, 1)
        elif name == "next_diff":
            out = cur - _shift(cur, -1)
        else:
            raise ValueError(f"unknown channel {name}")
    return np.nan_to_num(out, nan=0.0).reshape(values.shape).astype(np.float32)


def add_channels(
    meter: np.ndarray, values: np.ndarray, channels: list[str], train_idx: np.ndarray, observed: np.ndarray,
    scale: dict[str, float] | None = None, filled: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """meter: 정규화된 전력값 `[nb, n_days, 24]` -> `[nb, n_days, 24×C]` (채널 순서대로 24개씩), 채널별 scale.

    편차는 학습 Fold 관측값의 표준편차로 나누고 ±CLIP에서 자른다. scale을 주면 새로 추정하지 않는다.
    filled: 보간한 값 (deviation 참고). None이면 결측 시간의 편차는 0이다.
    """
    channels = check_channels(channels)
    parts, used = [meter], {}
    for name in channels[1:]:
        if name == MISSING:
            parts.append((~observed).astype(np.float32))
            continue
        dev = deviation(values, name, filled)
        used[name] = scale[name] if scale is not None else float(dev[train_idx][observed[train_idx]].std() + 1e-6)
        parts.append(np.clip(dev / used[name], -CLIP, CLIP))
    return np.concatenate(parts, axis=-1).astype(np.float32), used
