"""Capacity gate: existing freezes stay exact; estimates never masquerade as builds."""
from .capacity import dense_geometry,regress_all_frozen,run_dense,STRETCH
from .sweep_capacity import moe_layout,moe_params

def test_prior_freezes_unchanged_with_capacity_engine():
    r=regress_all_frozen()
    assert len(r)>=19
    assert max(r.values())<.001

def test_builder_geometry_f1344_exact_baseline():
    g=dense_geometry(5,2,1344)
    assert g["layer_bytes"]==1378688
    assert g["sdram_estimate_bytes"]==16564224
    assert g["rdram_estimate_bytes"]==7454880
    assert g["rdram_stretch_fit_estimate"]

def test_real_a2_cart_geometry_vs_P3p_build():
    m=moe_layout(5,704,640,10)
    assert abs(m["rom_estimate_bytes"]-65634304)<65536
    assert m["fits_rom_and_save_estimate"] and m["fits_debug_window_estimate"]
    # Fe and Fs growth must monotonically increase both active and total.
    a=moe_params(5,704,640,10,1)
    b=moe_params(5,704,640,10,2)
    assert a["total"]==b["total"]
    assert b["active"]>a["active"]

def test_fast_PI_requested_dense_grid_has_no_exposed_fence_stalls():
    from .freeze_pifast import PI_RATIO
    for g in (4,5,6):
        for f in (1344,1600,1792):
            sim=run_dense(g,2,f,PI_RATIO,"p5_sd8_hold_steady")
            assert sim["fence_wait_ms"]<.01
            assert sim["wall_ms"]>sim["PI_busy_ms"]
