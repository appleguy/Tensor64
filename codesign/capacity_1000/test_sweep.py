"""Byte-formula, PI-law, classification and Pareto-logic tests; the Tick identity check is opt-in (slow)."""
import os
from dataclasses import replace
from fractions import Fraction

import pytest

from codesign.tick_e2e.service_catalog import pi_v2_ticks

from . import model as M
from . import sweep as S
from . import tick_scale as T
from .model import REFERENCE as R, Geometry


def test_shipped_byte_formulas():
    assert M.shared_bytes(R) == 883_328
    assert M.expert_bytes(R) == 495_360
    assert M.stream_bytes_per_token(R) == 13_786_880
    assert M.head_bytes(R) == 1_089_792
    assert M.engram_projection_bytes(R) == 264_192
    assert M.ring_bytes(R) == 4_136_064
    assert M.embedding_bytes(R) == 16_384 * 272


def test_shipped_fit_ledgers():
    fit = M.fits(R)
    assert fit['rdram_bytes'] == 7_581_464 and fit['rdram_strict_headroom'] == 16_016
    assert fit['sdram_bytes'] == 66_715_648 and fit['sdram_headroom'] == 262_144
    assert fit['sdram_ok_worst'] and not fit['builder_gap_unplaceable']
    assert M.params(R) == {'total': 126_797_824, 'active': 38_324_224}
    assert M.sd_extra_ms(R) == 0.0


def test_ledger_is_additive_and_embedding_placement_is_not_rdram():
    components = M.rdram_ledger(R)
    assert components == {
        'shared_ring': 2_649_984, 'expert_ring': 1_486_080,
        'resident_head': 1_089_792, 'engram_projection': 264_192,
        'router_fp32': 204_800, 'hot_kv': 696_320,
        'width_scratch_delta': 0, 'fixed_anchor_including_code_ui_stack': 1_190_296,
    }
    assert sum(components.values()) == M.rdram_bytes(R)
    primary = replace(R, d_model=640, ffn_shared=576, ffn_expert=512, experts=10)
    on_sd = replace(primary, embed_on_sd=True)
    assert M.rdram_bytes(primary) == M.rdram_bytes(on_sd) == 8_253_816
    assert M.sdram_bytes(primary) - M.sdram_bytes(on_sd) == M.embedding_bytes(primary) == 4_456_448
    assert sum(M.rdram_ledger(on_sd).values()) == M.rdram_bytes(on_sd)


def test_hot_kv_512_and_stretch_risk():
    longer = replace(R, ctx=512)
    assert M.kv_bytes(R) == 696_320 and M.kv_bytes(longer) == 1_392_640
    assert M.rdram_bytes(longer) - M.rdram_bytes(R) == 696_320
    primary = replace(R, d_model=640, ffn_shared=576, ffn_expert=512, experts=10, embed_on_sd=True)
    assert M.fits(primary)['rdram_stretch_headroom'] == 103_412
    assert not M.fits(replace(primary, ctx=512))['rdram_ok_stretch']


def test_engram_sd_uses_actual_34_byte_rows_not_streamed_weight_tiles():
    # Frozen trained exporter lays out four 2-gram and four 3-gram heads.
    assert M.engram_sd_bytes_int4(R) == 429_504_512
    assert M.engram_sd_bytes_int4(replace(R, engram_scale=1.2)) == 515_403_776
    assert M.engram_sd_bytes_int4(replace(R, engram_scale=1.25)) == 536_881_152
    assert M.engram_sd_bytes_int4(replace(R, engram_scale=1.5)) == 644_255_744
    assert M.engram_sd_bytes_int4(replace(R, engram_scale=1.5)) > 512 * 1024 * 1024


def test_pi_law_matches_catalog_in_domain():
    for size in (512, 495_360, 883_328, 1_048_576):
        assert M.pi_transfer_ticks(size) == pi_v2_ticks(size)
    assert M.pi_transfer_ticks(883_328) == 2_126_905 and M.pi_transfer_ticks(495_360) == 1_192_769
    assert M.pi_transfer_ticks(2 * 1_048_576) > pi_v2_ticks(2 * 1_048_576)   # split pays a second setup


def test_pi_domain_flags_and_floor():
    assert M.pi_domain_flags(R) == []
    wide = replace(R, ffn_shared=2048, d_model=768)
    assert M.shared_bytes(wide) > M.PI_DOMAIN[1] and M.pi_domain_flags(wide)
    assert M.pi_floor_ms(R) == pytest.approx(708.197, abs=1e-3)


def test_geometry_validation():
    with pytest.raises(ValueError):
        replace(R, d_model=576).validate()          # 9 query heads over 2 kv heads
    with pytest.raises(ValueError):
        replace(R, ffn_shared=700).validate()       # not a whole 8x64 tile
    with pytest.raises(ValueError):
        replace(R, expert_slots=4).validate()
    assert replace(R, d_model=640).validate().n_heads == 10


def test_classify_synthetic_ids():
    assert T.classify('p00.wg.group0000.rsp', 'rsp_scaled_i4_group') == 'mat:wg:events'
    assert T.classify('p00.q.scales', 'sp_input_dma_scales_2d') == 'mat:q:scales'
    assert T.classify('load03.shared', 'pi_weight') == 'pi:shared'
    assert T.classify('load03.expert', 'pi_weight') == 'pi:expert'
    assert T.classify('p05.attention.head3', 'rsp_attention').startswith('attn')
    assert T.classify('p04.swiglu_expert', 'cpu_swiglu') == 'dim:fe'
    assert T.classify('p04.something_new', 'cpu_mystery').startswith('fallback')


def test_class_factors_identity_and_scaling():
    for cls in ('mat:wg:events', 'mat:eg:rows', 'mat:ed:K', 'attn', 'dim:d', 'dim:rope'):
        assert T.class_factor(cls, R) == 1
    wide = replace(R, ffn_shared=1408)
    assert T.class_factor('mat:wg:events', wide) == Fraction(1408, 704)
    assert T.class_factor('dim:fs', wide) == 2
    assert T.class_factor('pi:shared', wide) is None
    assert T.class_factor('attn', replace(R, d_model=768)) == Fraction(12, 8)


def row(ms, active, total, **kw):
    base = {'ms_upper': ms, 'active_params': active, 'total_params': total, 'rdram_tier': 'strict',
            'builder_gap_unplaceable': False, 'sdram_ok_worst': True}
    return {**base, **kw}


def test_pareto_drops_dominated_and_over_limit():
    rows = [row(800, 40, 100), row(900, 50, 100), row(950, 45, 100), row(1001, 90, 300),
            row(900, 50, 120), row(850, 60, 200, rdram_tier='stretch'), row(700, 10, 10, builder_gap_unplaceable=True),
            row(650, 30, 90, sdram_ok_worst=False)]
    strict = S.pareto(rows, strict_only=True)
    assert [(r['ms_upper'], r['total_params']) for r in strict] == [(800, 100), (900, 120)]
    stretch = S.pareto(rows, strict_only=False)
    assert (850, 200) in [(r['ms_upper'], r['total_params']) for r in stretch]
    assert all(r['ms_upper'] <= 1000 for r in stretch)


def test_recommend_picks_distinct_growth_rows():
    shipped = row(810, 100, 100)
    front = [shipped, row(850, 110, 150), row(930, 140, 160), row(900, 125, 400), row(990, 150, 90)]
    rec = S.recommend(front, shipped)
    assert rec['max_active']['active_params'] == 150
    assert rec['max_capacity']['total_params'] == 400
    assert rec['balanced_margin_75ms']['ms_upper'] <= 925
    picked = [id(r) for r in rec.values()]
    assert len(set(picked)) == len(picked) and id(shipped) not in picked


@pytest.mark.skipif(not os.environ.get('T64_CAP1000_SLOW'), reason='builds the Tick graph (about 1 min); set T64_CAP1000_SLOW=1')
def test_tick_identity_at_shipped_geometry():
    ref = T.RefTick(3, 3)
    assert ref.cadence('none')['cadence_ms'] == pytest.approx(803.202112, abs=1e-6)
    assert ref.cadence('lower')['cadence_ms'] == pytest.approx(809.099093, abs=1e-6)
    upper = ref.cadence('upper')
    assert upper['cadence_ms'] == pytest.approx(S.SHIPPED_UPPER_MS, abs=1e-6)
    assert upper['load_ms']['pi'] == pytest.approx(708.259328, abs=1e-6)
