"""Building-aware CV (SPEC 7.2)."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold


def building_folds(building_ids: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Building ID 기준 K-Fold. 반환되는 인덱스는 `building_ids`의 위치다."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(building_ids))
    folds = []
    for tr, va in GroupKFold(n_splits=n_splits).split(order, groups=building_ids[order]):
        folds.append((np.sort(order[tr]), np.sort(order[va])))
    return folds


def select_fold(building_ids: np.ndarray, fold: int, n_splits: int, seed: int):
    """fold < 0이면 전체 건물을 학습에 쓰고 검증 건물은 비운다 (최종 제출 학습)."""
    if fold < 0:
        return np.arange(len(building_ids)), np.array([], dtype=np.int64)
    return building_folds(building_ids, n_splits, seed)[fold]


def date_holdout(n_days: int, fold: int, n_splits: int, gap_days: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """1년을 연속된 n_splits 구간으로 나눠 fold번째 구간을 검증 날짜로 뺀다. 반환: (학습 날짜, 검증 날짜) `[n_days]` bool.

    같은 site 건물들은 같은 시각에 함께 이상으로 표시되는 일이 많아, 건물만 나누면 날짜를 외운 효과가 점수에 섞인다.
    검증 구간과 앞뒤 gap_days일은 학습 레이블로 쓰지 않는다.
    """
    if not 0 <= fold < n_splits:
        raise ValueError("date_holdout은 검증 Fold(0 이상)에서만 쓴다.")
    edges = np.linspace(0, n_days, n_splits + 1).astype(int)
    lo, hi = edges[fold], edges[fold + 1]
    days = np.arange(n_days)
    return (days < lo - gap_days) | (days >= hi + gap_days), (days >= lo) & (days < hi)


def date_masks(cv: dict, fold: int, n_days: int) -> tuple[np.ndarray, np.ndarray]:
    """config의 cv 섹션 -> (학습 날짜, 검증 날짜). date_holdout이 꺼져 있으면 모두 True (기존 동작)."""
    if not cv.get("date_holdout", False):
        return np.ones(n_days, dtype=bool), np.ones(n_days, dtype=bool)
    return date_holdout(n_days, fold, cv["n_splits"], cv.get("date_gap_days", 7))
