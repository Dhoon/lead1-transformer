"""Hour-level 평가지표 (SPEC 9.1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def gap_adjacent(observed: np.ndarray) -> np.ndarray:
    """관측된 시간 중 바로 앞이나 뒤 시간이 결측인 곳. observed: `[nb, n_days, 24]`. 자정을 넘겨 비교하고, 1년의 양 끝은 결측으로 보지 않는다."""
    obs = observed.reshape(len(observed), -1)
    near = np.zeros_like(obs)
    near[:, 1:] |= ~obs[:, :-1]
    near[:, :-1] |= ~obs[:, 1:]
    return (near & obs).reshape(observed.shape)


def core_hours(values: np.ndarray) -> np.ndarray:
    """주 지표(pr_auc_core)의 채점 대상: 결측 바로 옆 시간과 `meter_reading == 1`을 뺀 시간.

    두 경우의 이상은 전력 패턴이 아니라 기록 끊김이나 규칙 한 줄로 맞힐 수 있어 따로 본다. values: raw 값(결측 nan).
    """
    return ~gap_adjacent(~np.isnan(values)) & (values != 1)


def hourly_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """ROC-AUC(Kaggle 공식) + PR-AUC, F1, Precision, Recall. Threshold는 검증 정답으로 조정하지 않는다."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    out = {"n": int(len(y_true)), "pos_rate": float(y_true.mean()) if len(y_true) else 0.0}
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    return out
