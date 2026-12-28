"""Dual-Context Transformer: Zone/Type Encoder + Temporal Decoder + Hourly Head (SPEC 4)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import torch
from torch import nn

from src.models.hourly_conv import HourlyConvPath
from src.models.hourly_head import HourlyAnomalyHead
from src.models.patch_embedding import DayPatchEmbedding, SinusoidalDayPE
from src.models.set_encoder import CONTEXT_POOLINGS, JointDayEncoder, PerDayEncoder
from src.models.temporal_decoder import TemporalDecoder

CONTEXTS = ("zone", "type")
ENCODER_SCOPES = ("joint_days", "per_day_buildings")
# Decoder의 Zone/Type Cross-Attention 결합 방식. parallel_concat_mlp =
# docs/LEAD_v3pm_Parallel_Site_Type_CrossAttention_Change.md
CROSS_FUSIONS = ("sequential", "parallel_concat_mlp")

# SPEC 8.1에서 값이 하나로 확정된 키. 다른 값이 들어오면 구현과 SPEC이 어긋난 것이므로 거부한다.
FIXED = {
    "patch_size_hours": 24,
    "id_lookup_embedding": False,
    "decoder_window_days": "variable",
    "encoder_tokens_layout": "day_major",
    "target_first_per_day": True,
    "encoder_self_attention_temporal_mask": "none",
    "exclude_target_from_peers": False,
}
# Encoder 방식에 따라 하나로 정해지는 키 (docs/LEAD_Encoder_CrossAttention_Change.md 6장).
SCOPE_FIXED = {
    "joint_days": {"encoder_joint_days": True},
    "per_day_buildings": {
        "encoder_joint_days": False,
        "encoder_internal_day_pe": False,
        "same_building_attention_bias": False,
    },
}


@dataclass
class ModelConfig:
    d_model: int = 128
    n_heads: int = 4
    head_dim: int | None = 32
    d_ff: int = 512
    zone_encoder_layers: int = 2
    type_encoder_layers: int = 2
    decoder_layers: int = 2
    dropout: float = 0.1
    layer_norm: str = "pre"
    encoder_positional_encoding: str = "shared_sinusoidal_day"  # none = E8 Ablation
    decoder_positional_encoding: str = "sinusoidal_day"
    decoder_causal_mask: bool = True
    cross_attention_order: list[str] = field(default_factory=lambda: ["zone", "type"])  # E1–E3, E5
    ffn_after_each_attention: bool = True
    cross_attention_fusion: str = "sequential"  # 기본값 sequential이라 이전 Checkpoint도 그대로 불러온다.
    share_patch_embedding: bool = True  # [제안] Linear(24,D) 공유부터 시작
    # v1.0 (SPEC 4.2.1). 기본값 False = v0.9 Encoder라서 이전 Checkpoint도 그대로 불러온다. configs/train.yaml에서 켠다.
    target_role_embedding: bool = False  # E14
    same_building_attention_bias: bool = False  # E13
    same_building_bias_init: float = 0.0
    encoder_peers: str = "all"  # all = E4 / target_only = E1b
    # 기본값 joint_days = v1.0 Encoder라서 이전 Checkpoint도 그대로 불러온다.
    encoder_attention_scope: str = "joint_days"  # per_day_buildings = 날짜별 건물 Attention
    encoder_context_day_pe: str = "sinusoidal"  # per_day_buildings에서 추출한 날짜별 Context에 더하는 PE (none 가능)
    # per_day_buildings에서 Cross-Attention K/V로 넘길 날짜별 Context.
    # target_token = 대상 건물 1개 (KV T개), target_plus_peer_mean = 대상 + 유효 Peer 출력 평균 (KV 2T개),
    # all_buildings = 날짜별 전체 건물 출력 (KV T×G개)
    # (docs/LEAD_PeerSummary_2T_CrossAttention_Change.md). 기본값 target_token이라 이전 Checkpoint도 그대로 불러온다.
    encoder_context_pooling: str = "target_token"
    cross_attention_memory_layout: str = "day_major_target_peer"  # 2T Memory 배치 [t1, p1, t2, p2, ...]
    # docs/LEAD_v3pm_PeerOnly_AllPeer_Parallel_Change.md: peers_only = Zone/Type Encoder에서 대상 건물을 뺀다.
    # all_peers Pooling, day_major_peer Layout과 짝이다. 기본값이라 이전 Checkpoint도 그대로 불러온다.
    encoder_input_scope: str = "target_and_peers"
    fusion_include_availability: bool = False  # parallel_concat_mlp Fusion 입력에 Branch 존재 플래그 m_zone, m_type 추가
    # none = Window 전체 날짜 참조. same_day = d일 Query는 d일 Peer만 (같은 문서 7장, all_peers 전용)
    # causal = d일 Query는 d일까지의 Peer만 (미래 날짜 차단, all_peers 전용)
    cross_attention_temporal_mask: str = "none"
    max_window_days: int = 64
    # Day Token 입력 채널 수 C (data.input_channels 길이로 정해진다). 1 = 전력값만이라 이전 Checkpoint도 그대로 불러온다.
    input_channels: int = 1
    # 0 = 끔 (이전 Checkpoint와 같음). > 0이면 대상 건물의 시간별 입력을 Day Token을 거치지 않고 1D Conv로 보는 경로를
    # 추가해 24시간 logits에 더한다 (src/models/hourly_conv.py). 값은 Conv 은닉 채널 수.
    hourly_conv_channels: int = 0
    hourly_conv_kernel: int = 7
    hourly_conv_causal: bool = False  # True = 현재와 지난 시간만 본다

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model은 n_heads로 나누어떨어져야 한다.")
        if self.head_dim is not None and self.head_dim != self.d_model // self.n_heads:
            raise ValueError("head_dim은 d_model / n_heads와 같아야 한다.")
        if self.layer_norm not in ("pre", "post"):
            raise ValueError("layer_norm은 pre 또는 post.")
        if self.encoder_positional_encoding not in ("shared_sinusoidal_day", "none"):
            raise ValueError("encoder_positional_encoding: shared_sinusoidal_day | none")
        if self.decoder_positional_encoding not in ("sinusoidal_day", "none"):
            raise ValueError("decoder_positional_encoding: sinusoidal_day | none")
        if self.encoder_attention_scope not in ENCODER_SCOPES:
            raise ValueError(f"encoder_attention_scope: {' | '.join(ENCODER_SCOPES)}")
        if self.encoder_context_day_pe not in ("sinusoidal", "none"):
            raise ValueError("encoder_context_day_pe: sinusoidal | none")
        if self.encoder_context_pooling not in CONTEXT_POOLINGS:
            raise ValueError(f"encoder_context_pooling: {' | '.join(CONTEXT_POOLINGS)}")
        if self.encoder_context_pooling != "target_token" and not self.per_day:
            raise ValueError("encoder_context_pooling은 per_day_buildings Encoder에서만 바꿀 수 있다.")
        if self.encoder_input_scope not in ("target_and_peers", "peers_only"):
            raise ValueError("encoder_input_scope: target_and_peers | peers_only")
        peers_only = self.encoder_input_scope == "peers_only"
        if peers_only != (self.encoder_context_pooling == "all_peers"):
            raise ValueError("encoder_input_scope: peers_only와 encoder_context_pooling: all_peers는 함께 쓴다.")
        if peers_only and self.target_role_embedding:
            raise ValueError("peers_only Encoder에는 대상 Token이 없어 target_role_embedding: false여야 한다.")
        layout = "day_major_peer" if peers_only else "day_major_target_peer"
        if self.cross_attention_memory_layout != layout:
            raise ValueError(f"cross_attention_memory_layout: {layout} (encoder_input_scope={self.encoder_input_scope})")
        if self.cross_attention_temporal_mask not in ("none", "same_day", "causal"):
            raise ValueError("cross_attention_temporal_mask: none | same_day | causal")
        if self.cross_attention_temporal_mask != "none" and not (peers_only and self.fusion_include_availability):
            raise ValueError("same_day와 causal은 peers_only + all_peers + fusion_include_availability에서만 쓴다.")
        if self.fusion_include_availability and self.cross_attention_fusion != "parallel_concat_mlp":
            raise ValueError("fusion_include_availability는 parallel_concat_mlp에서만 쓴다.")
        if self.per_day and self.same_building_attention_bias:
            raise ValueError("per_day_buildings Encoder는 날짜 간 Attention이 없어 동일 건물 Bias를 쓰지 않는다.")
        if self.encoder_peers not in ("all", "target_only"):
            raise ValueError("encoder_peers: all | target_only")
        if self.cross_attention_fusion not in CROSS_FUSIONS:
            raise ValueError(f"cross_attention_fusion: {' | '.join(CROSS_FUSIONS)}")
        if self.cross_attention_fusion == "parallel_concat_mlp":
            if self.layer_norm != "pre":
                raise ValueError("parallel_concat_mlp는 layer_norm: pre에서만 쓴다.")
            if not self.ffn_after_each_attention:
                raise ValueError("parallel_concat_mlp는 Self-Attn 뒤 FFN, Fusion 뒤 FFN 구조로 고정이다 (ffn_after_each_attention: true).")
        order = list(self.cross_attention_order)
        if len(set(order)) != len(order) or not set(order) <= set(CONTEXTS):
            raise ValueError(f"cross_attention_order는 {CONTEXTS}의 중복 없는 부분 순열이어야 한다.")

    @classmethod
    def from_dict(cls, cfg: dict) -> "ModelConfig":
        for key, value in FIXED.items():
            if key in cfg and cfg[key] != value:
                raise ValueError(f"SPEC 확정 항목 {key}={value!r}와 다르다: {cfg[key]!r}")
        scope = cfg.get("encoder_attention_scope", "joint_days")
        for key, value in SCOPE_FIXED.get(scope, {}).items():
            if key in cfg and cfg[key] != value:
                raise ValueError(f"encoder_attention_scope={scope}이면 {key}={value!r}여야 한다: {cfg[key]!r}")
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in names})

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def per_day(self) -> bool:
        return self.encoder_attention_scope == "per_day_buildings"

    @property
    def contexts(self) -> tuple[str, ...]:
        return tuple(self.cross_attention_order)


class DualContextTransformer(nn.Module):
    """Train/Test 공통 전체 모델. 입력은 전력량뿐이며 forward는 Building ID를 받지 않는다."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, norm_first = cfg.d_model, cfg.layer_norm == "pre"
        self.patch = DayPatchEmbedding(d, channels=cfg.input_channels)
        self.day_pe = SinusoidalDayPE(d, max_days=max(512, cfg.max_window_days))
        enc_pe = self.day_pe if cfg.encoder_positional_encoding != "none" else None
        context_pe = self.day_pe if cfg.encoder_context_day_pe != "none" else None
        layers = {"zone": cfg.zone_encoder_layers, "type": cfg.type_encoder_layers}
        # nn.ModuleDict의 "type" 키는 내장 메서드와 충돌하므로 `zone_encoder`/`type_encoder` 속성으로 등록한다.
        for c in cfg.contexts:
            patch = self.patch if cfg.share_patch_embedding else DayPatchEmbedding(d, channels=cfg.input_channels)
            if cfg.per_day:
                encoder = PerDayEncoder(
                    patch, context_pe, d, cfg.n_heads, cfg.d_ff, layers[c], cfg.dropout, norm_first,
                    cfg.target_role_embedding, cfg.encoder_context_pooling,
                )
            else:
                encoder = JointDayEncoder(
                    patch, enc_pe, d, cfg.n_heads, cfg.d_ff, layers[c], cfg.dropout, norm_first,
                    cfg.target_role_embedding, cfg.same_building_attention_bias, cfg.same_building_bias_init,
                )
            setattr(self, f"{c}_encoder", encoder)
        self.decoder = TemporalDecoder(
            d, cfg.n_heads, cfg.d_ff, cfg.decoder_layers, cfg.dropout, norm_first,
            cfg.contexts, cfg.ffn_after_each_attention, cfg.decoder_causal_mask, cfg.cross_attention_fusion,
            cfg.fusion_include_availability, cfg.cross_attention_temporal_mask == "same_day",
            cfg.cross_attention_temporal_mask == "causal",
        )
        self.head = HourlyAnomalyHead(d)
        # 마지막에 만들어 나머지 가중치의 초기값이 Conv 없는 모델과 같다.
        self.hourly_conv = (
            HourlyConvPath(cfg.input_channels, cfg.hourly_conv_channels, cfg.hourly_conv_kernel, cfg.dropout, cfg.hourly_conv_causal)
            if cfg.hourly_conv_channels else None
        )

    def forward(
        self,
        target_daily: torch.Tensor,
        zone_daily: torch.Tensor | None = None,
        zone_mask: torch.Tensor | None = None,
        type_daily: torch.Tensor | None = None,
        type_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """target_daily: `[B, T, 24]`, {zone,type}_daily: `[B, T, G, 24]`, mask: `[B, T×G]` -> logits `[B, T, 24]`.
        input_channels = C > 1이면 입력의 마지막 축은 24×C다.

        Cross-Attention Memory: joint_days = 전체 Token `[B, T×G, D]`,
        per_day_buildings = 날짜별 대상 Context `[B, T, D]` 또는 [대상, Peer 평균] `[B, 2T, D]`.
        """
        h = self.patch(target_daily)
        if self.cfg.decoder_positional_encoding != "none":
            h = h + self.day_pe(h.shape[1])
        given = {"zone": (zone_daily, zone_mask), "type": (type_daily, type_mask)}
        memories = {}
        for c in self.cfg.contexts:
            daily, mask = given[c]
            if daily is None or mask is None:
                raise ValueError(f"{c} Encoder가 켜져 있으면 {c}_daily/{c}_mask가 필요하다.")
            encoder = getattr(self, f"{c}_encoder")
            if self.cfg.per_day:  # Encoder가 Memory Mask를 함께 만든다 (대상 슬롯은 항상 유효)
                memories[c] = encoder(daily, mask)
            else:
                memories[c] = (encoder(daily, mask), mask)
        logits = self.head(self.decoder(h, memories))
        return logits if self.hourly_conv is None else logits + self.hourly_conv(target_daily)


def model_inputs(batch: dict) -> dict:
    """Batch dict에서 모델 입력만 골라낸다. 레이블·observation_mask·행 정보는 전달하지 않는다."""
    keys = ("target_daily", "zone_daily", "zone_mask", "type_daily", "type_mask")
    return {k: batch[k] for k in keys if k in batch}
