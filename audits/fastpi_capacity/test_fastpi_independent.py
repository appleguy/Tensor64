"""Independent regression checks; no event-simulator imports or private captures."""
from pathlib import Path
from math import ceil
import csv

ROOT = Path(__file__).resolve().parents[2]
PLAN = (ROOT / "docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md").read_text()
HEAD = (ROOT / "docs/research_notes/2026-10-24_fast_pi_headroom_v1.md").read_text()
DATA = ROOT / "docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv"

def row(g, f, case="p5_sd8_hold_steady"):
    with DATA.open(newline="") as h:
        return next(r for r in csv.DictReader(h) if r["groups"] == str(g)
                    and r["ffn"] == str(f) and r["case"] == case
                    and r["pi"] == "fast" and not r["experts"])

def test_sim_table_hold_no_hold_and_critical_path():
    h = float(row(5, 1344)["ms_token"])
    n = float(row(5, 1344, "p5_steady")["ms_token"])
    assert abs(h-836.2010346666667)<1e-6 and abs(n-822.4604693333333)<1e-6
    assert abs(h-n-13.7405653333334)<1e-5
    for g,f in ((3,1344),(4,1344),(4,1600),(5,1344),(5,1600),(6,1344)):
        r=row(g,f); pi=float(r["PI_busy_ms"]); cpu=float(r["CPU_busy_ms"]); rsp=float(r["RSP_busy_ms"])
        assert float(r["ms_token"])>pi and cpu+rsp>pi and r["binding_resource"]=="RSP"
    assert "PI busy is not the whole critical path" in PLAN

def test_pi_speed_decimal_but_no_20_percent_real_speedup():
    ideal=2/(6*16e-9)/1e6
    assert abs(ideal-20.83333333)<1e-6
    assert abs(19.462/ideal-.934176)<.0001
    assert abs(23.003/19.462-1.182)<.001
    assert "+18.2%" in HEAD

def test_physical_ticks_and_error_rate():
    us=(631196-589824)*1e6/46875000/64
    assert abs(us-13.79)<.05
    assert abs(80800920/46875000-(32*2**20)/(19.466e6))<.01
    assert abs(1387/(32*2**20/4)-.00016534)<1e-6

def test_g6_64_mib_save_budget_labels():
    cap=64*2**20-128*2**10
    dense=int(row(6,1344)["cart_bytes"])
    assert dense==19321728 and abs((cap-dense)/2**20-45.448)<.01
    assert "45.45 MiB" in PLAN

def test_g6_moe_replaces_ffn_and_engram_rows():
    layers,d,vocab,f,fs,fe,e=12,512,8192,1344,704,640,7
    dense=vocab*d+d*d+layers*(4*d*d+3*d*f)
    shared=dense-layers*3*d*(f-fs)
    experts=layers*3*d*fe*e
    router=layers*d*e
    eng12=12*(98317+163841)*4*64
    assert dense==41811968 and experts==82575360
    assert shared+experts+router+eng12==917983232
    assert "0.918B" in PLAN

def test_engram_1x_12x_sector_exact():
    ns=(98317,163841)
    assert 4*sum(ceil(n/4) for n in ns)*512==134227968
    assert 4*sum(ceil(12*n/4) for n in ns)*512==1610698752
    assert 4*sum(ceil(12*n/15) for n in ns)*512+8192*512==433715200
    assert "8 reads/token" in PLAN

def test_check_cost_class_and_dma_not_double_counted():
    assert "836.201" in PLAN and "822.460" in PLAN
    assert "+36.689 ms/token" in PLAN
    assert "not a portable per-shape correction" in PLAN
    assert "59 clk/tile" in PLAN and "22.5 clk/tile" in PLAN
    assert "not additive" in PLAN

def test_engram_increment_exact():
    assert (98317+163841)*4*64==67112448
    assert (98317+163841)*4*64*11==738236928
    assert "+738M" in PLAN


def test_independent_dense_builder_formula_all_listed_shapes():
    for g, f in ((3,1344),(4,1344),(4,1600),(5,1344),(5,1600),(6,1344),(6,1600)):
        r=row(g,f)
        nlayer=2*g
        expected_params=8192*512+512**2+nlayer*(4*512**2+3*512*f)
        expected_cart=16564224+(nlayer-10)*(338432+774*f+64)+10*774*(f-1344)
        expected_ram=(7454880+3*774*(f-1344)+(nlayer-10)*(2*2*128*64+2*2*2*128*4+7*24+2*512*4)+(max(4*g-12,0)-8)*512*4)
        assert int(r["unique_params"])==expected_params
        assert int(r["cart_bytes"])==expected_cart
        assert int(r["rdram_bytes"])==expected_ram

def test_rls_word_cycle_is_approximate_not_exact():
    counts=(80800920,93965131,106080148,118951310)
    ideal_extra=(32*2**20//2)*.75   # CP0 46.875 MHz / PI clock 62.5 MHz
    deviations=[abs((b-a)/ideal_extra-1) for a,b in zip(counts,counts[1:])]
    assert max(deviations)>.03
    assert "not exactly one cycle" in HEAD


def test_rls_equal_sum_pair_3_is_outside_claimed_tolerance():
    pairs=((93965131,93964779),(106080148,106080141),(118951310,118955466))
    relative=[100*abs(a-b)/((a+b)/2) for a,b in pairs]
    assert relative[2]>.001
    assert "0.0035%" in HEAD


def test_control_overhead_differs_from_fast_overhead():
    usfast=(631196-589824)/64/46875000*1e6
    uscontrol=(828951-786432)/64/46875000*1e6
    assert 0.3<uscontrol-usfast<.5
    assert "14.17 us" in HEAD
