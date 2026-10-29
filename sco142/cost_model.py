"""SCO-142 ANALYTIC cost ledger, UNCLEAN; no Tensor64 runtime measurement.

Standalone Python standard library. Counts exclude scalar/norm/bias parameters,
quantization metadata, nonlinear ops, FF/MoE, Engram and embeddings unless named.
"""
import json

D = 512
T = 256
PI_BPS = 5_300_000  # Supplied single-rung anchor, NOT universal bandwidth.


def mamba(n, expand=2, p=64, g=1, k=4):
    inner = expand * D
    heads = inner // p
    conv_dim = inner + 2 * g * n
    linear = D * (2 * inner + 2 * g * n + heads) + D * inner
    conv = k * conv_dim
    recurrent_elements = inner * n
    state16 = 2 * recurrent_elements
    ring16 = 2 * k * conv_dim
    weights = linear + conv
    return dict(N=n, expand=expand, head_dim=p, heads=heads, groups=g,
                conv_width=k, projection_macs=linear, conv_macs=conv,
                weights_counted=weights,
                int4_payload_bytes=weights // 2,
                q6_payload_bytes=weights * 3 // 4,
                int8_payload_bytes=weights,
                recurrent_elements=recurrent_elements,
                recurrent_state_bytes={str(b): b * recurrent_elements // 8
                                       for b in [8, 16, 32]},
                conv_ring16_bytes=ring16,
                total_state16_bytes=state16 + ring16,
                fused_state_rw16_bytes=2 * state16,
                scan_multiplications=3 * recurrent_elements,
                scan_additions=2 * recurrent_elements,
                scan_dtx_extra_multiplies=inner,
                mac_equivalent_upper=weights + 3 * recurrent_elements,
                uncached_int4_pi_seconds=weights / 2 / PI_BPS)


def attention(kv_heads):
    kv_dim = kv_heads * 64
    weights = 2 * D * D + 2 * D * kv_dim
    return dict(query_heads=8, kv_heads=kv_heads, head_dim=64,
                projection_macs=weights, qk_av_macs=2 * T * D,
                total_macs=weights + 2 * T * D,
                int4_payload_bytes=weights // 2,
                q6_payload_bytes=weights * 3 // 4,
                int8_payload_bytes=weights,
                kv_state16_bytes=2 * T * kv_dim * 2,
                kv_write16_bytes=2 * kv_dim * 2,
                int8_kv_bytes=2 * T * kv_dim)


rows = [mamba(64), mamba(128), mamba(64, expand=1)]
attn = {"MHA": attention(8), "GQA2": attention(2), "MQA": attention(1)}
head_params = D * 128 + 16384 * 128
m64, m128, _ = rows
gqa = attn["GQA2"]
hybrid_weights = 4 * m64["int4_payload_bytes"] + gqa["int4_payload_bytes"]
hybrid_states = 8 * m64["total_state16_bytes"] + 2 * gqa["kv_state16_bytes"]
ledger = dict(
    schema="sco142.analytic_cost.v1", label="ANALYTIC / UNCLEAN",
    residuals=["supplied hardware anchors not independently remeasured",
               "Tensor64 repository/configuration/precision study inaccessible",
               "no quantization metadata, scalar parameters or full allocator ledger",
               "no training, inference, EMU, SIM or PHYS validation"],
    assumptions=dict(d=D, context=T, batch=1, pi_single_rung_Bps=PI_BPS),
    mamba=rows, attention=attn,
    rank128_head=dict(params=head_params, int4_payload_bytes=head_params // 2,
                      dense_macs=head_params),
    five_shared_groups_twice=dict(
        pure64_unique_mixer_int4_bytes=5 * m64["int4_payload_bytes"],
        pure64_state16_bytes=10 * m64["total_state16_bytes"],
        pure128_unique_mixer_int4_bytes=5 * m128["int4_payload_bytes"],
        pure128_state16_bytes=10 * m128["total_state16_bytes"],
        hybrid4ssm1gqa_unique_mixer_int4_bytes=hybrid_weights,
        hybrid4ssm1gqa_state16_bytes=hybrid_states,
        hybrid_plus_head_state_bytes=hybrid_weights + head_params // 2 + hybrid_states,
        hybrid_plus_head_state_runtime1MiB_bytes=hybrid_weights + head_params // 2 + hybrid_states + 2**20,
        hybrid_uncached_mixer_pi_seconds=2 * hybrid_weights / PI_BPS),
    anchors=dict(gemv512_seconds=94929 / 46_875_000,
                 gemv512_implied_MMACps=(512 * 512) / (94929 / 46_875_000) / 1e6,
                 model90m_int4_payload_bytes=90_000_000 // 2,
                 model90m_fullstream_pi_seconds=45_000_000 / PI_BPS))

# Independent shape/sanity checks; these validate arithmetic, not hardware fit.
assert m64["recurrent_elements"] == 16 * 64 * 64
assert m128["recurrent_state_bytes"]["16"] == 2 * m64["recurrent_state_bytes"]["16"]
assert attn["GQA2"]["kv_state16_bytes"] * 4 == attn["MHA"]["kv_state16_bytes"]
assert attn["MHA"]["projection_macs"] == 4 * D**2
assert hybrid_states == 1_384_448
print(json.dumps(ledger, indent=2, sort_keys=True))
