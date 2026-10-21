#!/usr/bin/env python3
"""Screen GPU candidates by Tensor64 workload class (no network, no spend).

Catalog inputs are dated snapshots, not live quotes. The original student-
training model and 4090/5090 measurements are retained; other outputs are
screening estimates, never measured Tensor64 rates.

Usage: cloud_gpu_value_model.py
"""
from dataclasses import dataclass
from typing import Optional


BASE_TOK_S = 327_900.0  # MEASURED compiled student workload, RTX 4090
BASE_BF16_TF = 165.2    # REPORTED dense BF16, RTX 4090
BASE_BW_GBS = 1_008.0   # REPORTED peak GDDR6X bandwidth, RTX 4090
BASE_PRICE = 0.34       # Community catalog snapshot, 2026-10-21 01:4x PDT
NEED_GB = 18.8 * 1.10   # MEASURED wave41 peak + 10% headroom

ALM_FLOPS_PER_TOKEN = 3.3e9  # ANALYTIC, run sheet Cost section
ALM_UTIL = 0.27              # ANALYTIC: 45 TF/s plan / 165.2 TF/s 4090 peak
ALM_LOGIT_BYTES_PER_TOKEN = 2.5e6  # ANALYTIC traffic allowance; FP32 casts are chunked
SCORE_UTIL = ALM_UTIL
SCORE_LOGIT_BYTES_PER_TOKEN = ALM_LOGIT_BYTES_PER_TOKEN
DECODE_WEIGHT_BYTES_PER_ACTIVE_BF16_B = 2e9


@dataclass(frozen=True)
class Card:
    name: str
    vram_gb: Optional[float]
    bf16_tf: Optional[float]
    bw_gbs: Optional[float]
    community: Optional[float]
    secure: Optional[float]
    family: str
    status: str = "RunPod current catalog"
    note: str = ""
    community_tier_unverified: bool = False


# Prices from the Community/POD list-gpu-types snapshot (2026-10-21 01:4x PDT)
# where retained, and the RunPod GPU Models page (accessed 2026-10-21) otherwise.
# On page-only rows the displayed Community/Secure toggle selection is not exposed
# in the captured text, so the displayed price's tier is not independently proven.
# Secure prices are the 2026-10-20 17:1x list-gpu-types snapshot recorded in
# docs/research_notes/2026-10-20_runpod_inference_efficiency_v1.md. None means
# that a matching tier/SKU price was not preserved.
CARDS = [
    Card("B300", 270, 2250, 7700, 6.94, 8.99, "Blackwell Ultra", note="Conservative HGX B300 model: 270 GB / 7.7 TB/s. RunPod advertises 288 GB; exact HGX B300 vs GB300 NVL72 SKU is unverified. Dense BF16 is half of the sparse spec.", community_tier_unverified=True),
    Card("H200", 141, 989.5, 4800, 3.59, 5.29, "Hopper", community_tier_unverified=True),
    Card("B200", 180, 2250, 8000, 5.98, 7.99, "Blackwell", note="Dense BF16 derived as half of NVIDIA's sparse rate.", community_tier_unverified=True),
    Card("RTX PRO 6000 Blackwell", 96, None, 1792, 1.69, 2.49, "Blackwell", note="Workstation/Server edition match and dense BF16 rate are unverified.", community_tier_unverified=True),
    Card("H100 NVL", 94, 835.5, 3900, 2.59, 3.19, "Hopper", community_tier_unverified=True),
    Card("H100 PCIe", 80, None, 2000, 1.99, 2.89, "Hopper", note="Dense BF16 sources conflict; exclude projections pending SKU-rate verification."),
    Card("H100 SXM", 80, 989.5, 3350, 2.69, 3.99, "Hopper", community_tier_unverified=True),
    Card("A100 PCIe 80GB", 80, 312, 1935, 1.19, 1.79, "Ampere", community_tier_unverified=True),
    Card("A100 SXM 80GB", 80, 312, 2039, 1.39, 1.79, "Ampere", community_tier_unverified=True),
    Card("L40S", 48, 362.1, 864, 0.79, 1.09, "Ada"),
    Card("RTX 6000 Ada", 48, 364.2, 960, 0.74, 0.99, "Ada"),
    Card("A40", 48, 149.7, 696, 0.35, 0.59, "Ampere", community_tier_unverified=True),
    Card("L40", 48, None, 864, 0.69, 0.82, "Ada", note="Dense BF16 rate not carried into the current model.", community_tier_unverified=True),
    Card("RTX A6000", 48, 155, 768, 0.33, 0.59, "Ampere"),
    Card("RTX 5090", 32, 209.5, 1792, 0.69, 1.19, "Blackwell consumer"),
    Card("L4", 24, 121, 300, 0.44, 0.59, "Ada", community_tier_unverified=True),
    Card("RTX 3090", 24, 71, 936, 0.22, 0.50, "Ampere"),
    Card("RTX 4090", 24, 165.2, 1008, 0.34, 0.89, "Ada"),
    Card("RTX A5000", 24, 111, 768, 0.16, 0.27, "Ampere"),
    Card("RTX PRO 6000 MIG 24GB", 24, None, None, 0.50, None, "Blackwell MIG", note="MIG compute/bandwidth share not published; Secure rate not preserved.", community_tier_unverified=True),
    Card("RTX 2000 Ada", 16, None, None, 0.50, None, "Ada", note="Dense BF16 rate, bandwidth for the listed 16GB variant, and Secure rate not preserved.", community_tier_unverified=True),
    # RunPod Community catalog snapshot entries outside the current GPU Models
    # page; retain these as historical/probe-only rows, not current offers.
    Card("RTX 5080", 16, 112.6, 960, 0.39, None, "Blackwell consumer", "2026-10-21 model snapshot only", "16 GB; 112.6 dense BF16 TF/s from NVIDIA RTX Blackwell Table 4; prior model says wave arms do not fit."),
    Card("RTX 4070 Ti", 12, 97.5, 504, 0.19, None, "Ada", "2026-10-21 model snapshot only", "97.5 dense BF16 TF/s and 504 GB/s from NVIDIA RTX Blackwell Table 5; 12 GB does not fit current arms."),
    Card("A100 PCIe 40GB", 40, 312, 1555, None, None, "Ampere", "2026-10-21 catalog mention; price not retained", "Appeared as LOW stock; rate unavailable."),
    Card("RTX 3070", 8, 40.6, 448, None, None, "Ampere", "2026-10-21 catalog mention; price not retained", "40.6 dense BF16 TF/s and 448 GB/s per NVIDIA Ampere GA102 paper; appeared as LOW stock."),
    Card("RTX A2000", 12, None, 288, None, None, "Ampere", "2026-10-21 catalog mention; price not retained", "Appeared as LOW stock; exact SKU/rate unavailable."),
    Card("V100", 16, None, 900, None, None, "Volta", "2026-10-21 catalog mention; price not retained", "Appeared as LOW stock; lacks native BF16 Tensor Core."),
]

# Owner-supplied local spare cards. These are not RunPod catalog offers.
LOCAL = [
    Card("Owner RTX 3070 x2", 8, 40.6, 448, None, None, "Ampere", "Owner spare", "40.6 dense BF16 TF/s per card (81.3 sparse); two cards are separate devices. Prior 35-50k tok/s/card estimate applies to tuned small arms, not the compiled baseline."),
    Card("Owner RTX 2080", 8, None, 448, None, None, "Turing", "Owner spare", "No hardware BF16; current Triton Windows support is version-limited."),
    Card("Owner Vega (SKU unknown)", None, None, None, None, None, "AMD Vega", "Owner spare", "Exact GPU, VRAM, bandwidth, and supported stack unknown."),
    Card("Owner RX 5700 XT", 8, None, 448, None, None, "AMD RDNA1", "Owner spare", "No native BF16; outside AMD's official current ROCm GPU list."),
    Card("Owner RX 580", 8, None, 256, None, None, "AMD Polaris", "Owner spare", "No native BF16; outside AMD's official current ROCm GPU list."),
]

# These are the measurements/prior multipliers from the existing training model.
# Every other card uses the same compiled-workload roofline split documented in
# cloud_gpu_fit_survey_v2.md, then a +/-25% sensitivity band (not a CI).
TRAINING_REL = {
    "RTX 4090": (1.00, 1.00, 1.00),
    "RTX 5090": (1.28, 1.30, 1.31),
    "RTX 5080": (0.60, 0.68, 0.80),
    "RTX 3090": (0.40, 0.45, 0.55),
    "RTX A5000": (0.50, 0.60, 0.70),
    "RTX A6000": (0.70, 0.80, 0.95),
    "L40S": (1.20, 1.50, 1.80),
    "RTX 6000 Ada": (1.30, 1.50, 1.80),
    "H100 PCIe": (1.80, 2.40, 3.00),
}


def train_rel(card: Card):
    if card.name in TRAINING_REL:
        return TRAINING_REL[card.name]
    if card.bf16_tf is None or card.bw_gbs is None:
        return None
    # Compiled-workload split: 45% compute, 40% memory-bandwidth-bound,
    # 15% fixed. This is a projection, not a universal GPU speed law.
    a = card.bf16_tf / BASE_BF16_TF
    b = card.bw_gbs / BASE_BW_GBS
    central = 1.0 / (0.45 / a + 0.40 / b + 0.15)
    return central * 0.75, central, central * 1.25


def class_fit(card: Card, need: float, margin: float = 0.10):
    if card.vram_gb is None:
        return "UNVERIFIED"
    if card.vram_gb < need:
        return "NO"
    if card.vram_gb < need * (1 + margin):
        return "TIGHT"
    return "YES"


def cost_per_b(price: Optional[float], tok_s: Optional[float]):
    if price is None or tok_s is None or tok_s <= 0:
        return None
    if price == 0:
        return 0.0
    return price * 1e9 / (tok_s * 3600)


def fmt(value, digits=0):
    if value is None:
        return "UNVERIFIED"
    if digits == 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def prices(card: Card):
    if card.status == "Owner spare":
        return "owner-supplied / no cloud quote"
    community = ('$'+format(card.community, '.2f')+('†' if card.community_tier_unverified else '')) if card.community is not None else 'UNVERIFIED'
    secure = ('$'+format(card.secure, '.2f')) if card.secure is not None else 'UNVERIFIED'
    return f"{community} / {secure}"


def cost_pair(card: Card, tok_s: Optional[float]):
    if card.status == "Owner spare":
        return "local rent $0 (power excluded)"
    community = cost_per_b(card.community, tok_s)
    secure = cost_per_b(card.secure, tok_s)
    return f"{fmt(community, 2)} / {fmt(secure, 2)}"


def main():
    print("Evidence: MEASURED only for RTX 4090/5090 student baseline; all other rates below are ESTIMATES or UNVERIFIED.")
    print("Prices: Community direct snapshot where retained; other visible page rates have tier UNVERIFIED; Secure = 2026-10-20 17:1x PDT where preserved.")
    print("Normalized decode: 1B active BF16 parameters = 2 GB weights/token; multiply tok/s by 1B / actual bytes per generated token.")
    print()
    header = "| GPU | VRAM | BF16 dense TF/s | BW GB/s | Community / Secure $/h | Student tok/s; $/B C/S | ALM tok/s; $/B C/S | Scoring tok/s 0.8B/4B; $/B 4B C/S | Decode tok/s per 1B BF16 active; $/B C/S | Fits: student 19G / ALM 16G / big batch 48G / score 4B 15G |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    print(header)
    print(sep)
    for card in CARDS + LOCAL:
        rel = train_rel(card)
        student = BASE_TOK_S * rel[1] if rel else None
        # ALM uses the 4090 planning throughput (45 TF/s) to set utilization;
        # logits' materialization/read traffic caps the compute roofline if lower.
        compute = card.bf16_tf * 1e12 * ALM_UTIL if card.bf16_tf is not None else None
        mem = card.bw_gbs * 1e9 / ALM_LOGIT_BYTES_PER_TOKEN if card.bw_gbs is not None else None
        alm = min(compute / ALM_FLOPS_PER_TOKEN, mem) if compute is not None and mem is not None else None
        score_compute = card.bf16_tf * 1e12 * SCORE_UTIL if card.bf16_tf is not None else None
        score_mem = card.bw_gbs * 1e9 / SCORE_LOGIT_BYTES_PER_TOKEN if card.bw_gbs is not None else None
        score_08 = min(score_compute / 1.39e9, score_mem) if score_compute is not None and score_mem is not None else None
        score_4 = min(score_compute / 9.72e9, score_mem) if score_compute is not None and score_mem is not None else None
        decode = card.bw_gbs * 1e9 / DECODE_WEIGHT_BYTES_PER_ACTIVE_BF16_B if card.bw_gbs is not None else None
        print(
            f"| {card.name} | {fmt(card.vram_gb, 0) if card.vram_gb is not None else 'UNVERIFIED'} GB "
            f"| {fmt(card.bf16_tf, 1) if card.bf16_tf is not None else 'UNVERIFIED'} "
            f"| {fmt(card.bw_gbs, 0) if card.bw_gbs is not None else 'UNVERIFIED'} "
            f"| {prices(card)} "
            f"| {fmt(student)}; {cost_pair(card, student)} "
            f"| {fmt(alm)}; {cost_pair(card, alm)} "
            f"| {fmt(score_08)}/{fmt(score_4)}; {cost_pair(card, score_4)} "
            f"| {fmt(decode)}; {cost_pair(card, decode)} "
            f"| {class_fit(card,19)} / {class_fit(card,16)} / {class_fit(card,48)} / {class_fit(card,15)} |"
        )
    print()
    print(f"Old wave-arm fit gate: {NEED_GB:.1f} GB; 48 GB class is nominally sufficient but tight with 10% reserve. Big-batch matrix uses 48 GB raw and labels <52.8 GB as tight.")
    print("Secure $/B, when available, uses price * 1e9 / (3600 * class tok/s); local spare-card use is $0 incremental GPU rent, excluding electricity and system costs.")


if __name__ == "__main__":
    main()
