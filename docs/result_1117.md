# 학습 결과 요약 (2026-11-17)

[result_1112.md](result_1112.md) 이후의 v3(Day Token) 결과다. 브랜치 `feat/per-day-encoder`. 모두 v3_pm(결측 Peer 가리기)을 바탕으로 한다.
- v3_pm_parallel: Zone/Type Cross-Attention을 병렬로 하고 MLP로 합침, fold 0 ([LEAD_v3pm_Parallel_Site_Type_CrossAttention_Change.md](LEAD_v3pm_Parallel_Site_Type_CrossAttention_Change.md))
- v3_pm_parallel_dec3: 위 모델 + Decoder 3층, 5-fold
- PeerOnly: Encoder에서 대상 건물을 빼고, 모든 Peer 날짜 Token을 K/V로 씀, 5-fold ([LEAD_v3pm_PeerOnly_AllPeer_Parallel_Change.md](LEAD_v3pm_PeerOnly_AllPeer_Parallel_Change.md))
- PeerOnly e3d3: Encoder 3층 / Decoder 3층, fold 0
- PeerOnly Same-day: d일 Query는 d일 Peer만 봄(같은 문서 7장), fold 0

**공통 조건**
- Fold: `select_fold`, seed 42. 검증 건물 40개
- 평가: T=64일 고정 Window
- 지표: ROC-AUC / PR-AUC / F1(threshold 0.5) / 최고 F1
  - 최고 F1은 검증 정답으로 threshold를 고른 값이다. 비교용이다.
- Baseline: E0 LightGBM, 후처리 전(raw)
- best.pt는 F1@0.5로 고른다. 그래서 마지막 epoch 값도 같이 본다.
- 학습: 10 epoch, T4

## 핵심 결론

1. **PeerOnly 5-fold 평균: ROC 0.919 / PR 0.674 / F1 0.679 / 최고 F1 0.682.** v3 계열 최고다.
   - v3_pm 대비 +0.004 / +0.001 / +0.003 / +0.004. 차이가 작다. seed 하나로는 같은 수준으로 본다.
   - 파라미터는 v3_pm보다 적다(1.86M vs 1.99M).
2. **층을 늘려도 좋아지지 않았다.**
   - Decoder 3층(dec3) 5-fold 평균 PR 0.666. v3_pm(0.673)보다 낮다.
   - PeerOnly e3d3 fold 0 PR 0.652. 2층(0.669)보다 낮다.
3. **Same-day 마스크는 나빠졌다.** fold 0 PR 0.648, 최고 F1 0.660. 모든 날짜를 보는 PeerOnly(0.669 / 0.700)보다 낮다.
   - 초반은 빠르다(epoch 0 PR 0.524 vs 0.440). epoch 3이 최고이고 그 뒤로 떨어진다.
   - 다른 날짜의 Peer 정보가 도움이 되고 있었던 것으로 본다.
4. **Baseline과의 차이는 그대로다.** PR −0.09, ROC −0.04, 최고 F1 −0.05.
   - F1@0.5만 Transformer가 높다(0.679 vs 0.560). 이유는 4장.

## 1. 변경 내용

| 실험 | config | 파라미터 | 바뀐 점 |
|---|---|---|---|
| v3_pm | `configs/v3_pm.yaml` | 1,990,296 | 기준 (result_1112) |
| v3_pm_parallel | `configs/v3_pm_parallel.yaml` | 1,857,432 | Zone/Type Cross 병렬, `[Z; O_zone; O_type]` → MLP |
| v3_pm_parallel_dec3 | `configs/v3_pm_parallel_dec3.yaml` | 2,385,816 | 위 + Decoder 3층 |
| PeerOnly | `configs/v3_pm_peeronly_allpeer_parallel.yaml` | 1,857,432 | 아래 참고 |
| PeerOnly e3d3 | `configs/v3_pm_peeronly_allpeer_parallel_e3d3.yaml` | 2,782,616 | Zone/Type Encoder 3층, Decoder 3층 |
| PeerOnly Same-day | `configs/v3_pm_peeronly_allpeer_parallel_sameday.yaml` | 1,857,432 | `cross_attention_temporal_mask: same_day` |

PeerOnly 구조:
- `encoder_input_scope: peers_only`: Zone/Type Encoder에 대상 건물(그룹 열 0)을 넣지 않는다. 대상 건물 정보는 Decoder Query 쪽에만 있다.
- `context_pooling: all_peers`: 날짜마다 Peer 하나를 요약하지 않고, 모든 Peer의 날짜 Token을 K/V로 쓴다. 모양 `[B, T×G_peer, D]`, 날짜 순서대로 놓는다. 같은 날짜의 Peer에는 같은 날짜 위치 인코딩을 더한다.
- `fusion_include_availability: true`: Window 안에 유효한 Peer가 하나도 없으면 그 Branch 출력을 0으로 바꾸고, 존재 플래그(0/1)를 Fusion MLP 입력에 붙인다.

Same-day 마스크:
- Cross-Attention Mask `[B×H, T, T×G]`. 날짜가 같고 유효한 Key만 허용한다.
- 그날 유효 Peer가 없으면 그 날짜 출력은 0, 플래그는 0이다(날짜별 플래그).

테스트: `tests/test_peeronly_allpeer.py` (21개). 전체 111개 통과.

## 2. 5-fold 결과 (best.pt 기준)

ROC / PR / F1@0.5 / 최고 F1. 괄호는 F1@0.5의 P / R.

| fold | Baseline | v3_pm | dec3 | PeerOnly | PeerOnly best epoch |
|---|---|---|---|---|---|
| 0 | 0.956 / 0.708 / 0.480 / 0.699 | 0.896 / 0.660 / 0.679 / 0.681 | 0.885 / 0.628 / 0.641 / 0.642 | **0.902 / 0.669 / 0.699 / 0.700** (0.896 / 0.573) | 9 |
| 1 | 0.981 / 0.839 / 0.614 / 0.783 | 0.943 / 0.728 / 0.717 / 0.718 | 0.937 / 0.722 / 0.717 / 0.721 | 0.940 / 0.729 / 0.720 / 0.721 (0.799 / 0.655) | 9 |
| 2 | 0.938 / 0.752 / 0.606 / 0.749 | 0.892 / 0.666 / 0.688 / 0.694 | 0.897 / 0.660 / 0.680 / 0.681 | 0.908 / 0.667 / 0.682 / 0.685 (0.859 / 0.566) | 8 |
| 3 | 0.974 / 0.802 / 0.550 / 0.763 | 0.947 / 0.730 / 0.703 / 0.704 | 0.935 / 0.721 / 0.722 / 0.724 | 0.942 / 0.722 / 0.712 / 0.714 (0.870 / 0.603) | 9 |
| 4 | 0.956 / 0.718 / 0.549 / 0.681 | 0.900 / 0.581 / 0.594 / 0.596 | 0.919 / 0.599 / 0.596 / 0.597 | 0.901 / 0.584 / 0.583 / 0.588 (0.652 / 0.527) | 8 |
| **평균** | **0.961 / 0.764** / 0.560 / **0.735** | 0.915 / 0.673 / 0.676 / 0.678 | 0.915 / 0.666 / 0.671 / 0.673 | 0.919 / 0.674 / 0.679 / 0.682 | |

- 마지막 epoch(9) 평균: v3_pm 0.916 / 0.673 / 0.675 / 0.678, dec3 0.915 / 0.665 / 0.670 / 0.672, PeerOnly 0.918 / 0.673 / 0.678 / 0.680.
- PeerOnly는 fold 0, 2에서 좋고 fold 3에서 v3_pm보다 낮다(PR 0.730 → 0.722). 모든 fold에서 좋은 것은 아니다.
- dec3는 fold 4만 v3_pm보다 좋고(PR +0.018) fold 0은 −0.032다.

## 3. fold 0 비교 (best.pt 기준)

| 모델 | ROC | PR | F1@0.5 (P / R) | 최고 F1 (thr) | best epoch |
|---|---|---|---|---|---|
| Baseline | 0.956 | 0.708 | 0.480 | 0.699 | |
| v3_pm | 0.896 | 0.660 | 0.679 (0.827 / 0.575) | 0.681 (0.45) | 9 |
| v3_pm_parallel | 0.878 | 0.657 | 0.671 (0.868 / 0.547) | 0.672 (0.40) | 8 |
| v3_pm_parallel_dec3 | 0.885 | 0.628 | 0.641 (0.781 / 0.544) | 0.642 (0.51) | 6 |
| **PeerOnly** | **0.902** | **0.669** | **0.699** (0.896 / 0.573) | **0.700** (0.43) | 9 |
| PeerOnly e3d3 | 0.902 | 0.652 | 0.673 (0.826 / 0.567) | 0.675 (0.46) | 9 |
| PeerOnly Same-day | 0.889 | 0.648 | 0.658 (0.809 / 0.554) | 0.660 (0.46) | 3 |

- Same-day 마지막 epoch: 0.887 / 0.616 / 0.625 (0.658 / 0.594) / 0.636 (0.74). epoch 3 이후 Precision이 0.81 → 0.66으로 떨어진다.

fold 0 epoch별 PR:

| epoch | v3_pm | parallel | PeerOnly | e3d3 | Same-day |
|---|---|---|---|---|---|
| 0 | 0.472 | 0.442 | 0.440 | 0.467 | **0.524** |
| 1 | 0.488 | 0.510 | 0.541 | 0.550 | 0.514 |
| 2 | 0.571 | 0.562 | 0.502 | 0.542 | 0.608 |
| 3 | 0.572 | 0.570 | 0.620 | 0.618 | **0.648** |
| 4 | 0.619 | 0.592 | 0.583 | 0.625 | 0.611 |
| 5 | 0.605 | 0.620 | 0.621 | 0.625 | 0.628 |
| 6 | 0.636 | 0.648 | 0.662 | 0.651 | 0.633 |
| 7 | 0.653 | 0.652 | 0.661 | 0.632 | 0.624 |
| 8 | 0.659 | 0.657 | 0.668 | 0.649 | 0.616 |
| 9 | 0.660 | 0.659 | **0.669** | 0.652 | 0.616 |

## 4. 왜 Baseline보다 ROC/PR은 낮은데 F1@0.5는 높은가

- Baseline LightGBM은 1:1 언더샘플링 데이터로 학습한다. 그래서 확률이 부풀려져 있다. threshold 0.5에서 P 0.36~0.51, R 0.73~0.87이다. 공격이라고 너무 많이 말한다.
- Transformer는 원래 비율(양성 약 2%)로 학습한다. 0.5가 최적 threshold 근처다(PeerOnly 최적 0.43~0.60).
- threshold를 각자 최적으로 맞추면(최고 F1) Baseline이 높다. 평균 0.735 vs 0.682.
- 즉 F1@0.5의 차이는 threshold 위치 차이다. 순위 능력(ROC, PR)과 최고 F1은 Baseline이 앞선다.

## 5. epoch별 평균 (5 fold, ROC / PR / F1)

| epoch | v3_pm | dec3 | PeerOnly |
|---|---|---|---|
| 0 | 0.852 / 0.497 / 0.491 | 0.846 / 0.470 / 0.464 | 0.851 / 0.477 / 0.480 |
| 1 | 0.879 / 0.539 / 0.528 | 0.880 / 0.549 / 0.544 | 0.879 / 0.543 / 0.527 |
| 2 | 0.895 / 0.589 / 0.569 | 0.893 / 0.555 / 0.537 | 0.899 / 0.583 / 0.570 |
| 3 | 0.901 / 0.600 / 0.600 | 0.902 / 0.618 / 0.618 | 0.906 / 0.610 / 0.602 |
| 4 | 0.903 / 0.630 / 0.641 | 0.913 / 0.637 / 0.636 | 0.906 / 0.628 / 0.625 |
| 5 | 0.903 / 0.643 / 0.646 | 0.913 / 0.647 / 0.646 | 0.911 / 0.649 / 0.644 |
| 6 | 0.914 / 0.658 / 0.654 | 0.914 / 0.659 / 0.661 | 0.917 / 0.664 / 0.660 |
| 7 | 0.914 / 0.668 / 0.670 | 0.915 / 0.656 / 0.655 | 0.916 / 0.664 / 0.670 |
| 8 | 0.915 / 0.671 / 0.673 | 0.916 / 0.664 / 0.669 | 0.918 / 0.673 / 0.678 |
| 9 | 0.916 / 0.673 / 0.675 | 0.915 / 0.665 / 0.670 | 0.918 / 0.673 / 0.678 |

- 세 모델 모두 epoch 8~9에서 거의 멈춘다. 10 epoch에서 크게 덜 배운 것은 아니다.

## 6. 해석과 다음 단계

- 구조를 바꿔도 PR은 0.666~0.674 사이다. v3 계열은 이 근처에서 막혀 있다.
- PeerOnly가 평균으로는 가장 좋지만 v3_pm과의 차이(PR +0.001)는 실행 간 편차보다 작을 수 있다. 장점은 파라미터가 적고 구조가 단순하다는 것이다.
- 층 추가(dec3, e3d3)는 모두 나빠졌다. 모델 크기는 병목이 아니다.
- Same-day는 초반 학습은 빠르지만 일찍 과적합된다. 다른 날짜 Peer를 막는 제약이 너무 강한 것으로 본다.
- 다음 단계 후보:
  1. 다른 seed로 v3_pm / PeerOnly 재실행해 편차 확인
  2. Same-day를 완화: d일 주변 ±k일 Peer 허용
  3. Baseline과의 PR 차이(−0.09)가 어떤 건물/공격 유형에서 나는지 확인

## 결과 파일

| 실험 | 경로 | 학습 시각 (KST) |
|---|---|---|
| v3_pm_parallel fold 0 | `runs/v3_pm_parallel/fold0` | 11-13 11:24 ~ 11:40 |
| v3_pm_parallel_dec3 5-fold | `runs/v3_pm_parallel_dec3/fold{0..4}` | 11-13 11:50 ~ 13:29 |
| PeerOnly 5-fold | `runs/v3_pm_peeronly_allpeer_parallel/fold{0..4}` | 11-13 15:27 ~ 17:12 |
| PeerOnly e3d3 fold 0 | `runs/v3_pm_peeronly_allpeer_parallel_e3d3/fold0` | 11-13 18:10 ~ 18:39 |
| PeerOnly Same-day fold 0 | `runs/v3_pm_peeronly_allpeer_parallel_sameday/fold0` | 11-16 11:19 ~ 11:40 |

각 fold 폴더: `metrics.json`, `{best,last}.threshold_T64.json`, `{best,last}.val_T64.npz`. 로그는 `runs/<실험>/fold{k}.log`.
