"""시간별 Conv 경로: 하루를 Token 하나로 줄이지 않고 각 시간의 앞뒤 몇 시간을 직접 본다."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

HOURS = 24


class HourlyConvPath(nn.Module):
    """`[B, T, 24×C]` -> logits `[B, T, 24]`. 날짜를 이어 붙인 시간축에서 Conv하므로 자정을 넘어서도 본다.

    Conv 2층이라 앞뒤 `2 × (kernel // 2)`시간을 본다 (kernel 7이면 ±6시간, 미래 포함). Window 밖은 0으로 채운다.
    causal=True면 왼쪽만 채워 현재와 지난 `2 × (kernel - 1)`시간만 본다 (kernel 7이면 12시간).
    마지막 층을 0으로 초기화해 학습 시작 시점의 출력은 이 경로가 없는 모델과 같다.
    """

    def __init__(self, in_channels: int, hidden: int, kernel: int = 7, dropout: float = 0.1, causal: bool = False):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("hourly_conv_kernel은 홀수여야 한다.")
        self.in_channels = in_channels
        self.left_pad = 2 * (kernel - 1) if causal else 0  # 2층 몫을 앞에서 한 번에 채운다
        pad = 0 if causal else kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel, padding=pad), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel, padding=pad), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, daily: torch.Tensor) -> torch.Tensor:
        b, t, _ = daily.shape
        x = daily.reshape(b, t, self.in_channels, HOURS).permute(0, 2, 1, 3).reshape(b, self.in_channels, t * HOURS)
        if self.left_pad:
            x = F.pad(x, (self.left_pad, 0))
        return self.net(x).reshape(b, t, HOURS)
