"""Tests for the fail-closed Ares cell report (synthetic RAM text, no ROM needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ares_cells_report as r

TOK = [(i, 4682, c) for i, c in enumerate(["8c238963", "121792b6", "f65ceb80", "e37b7bab"])]


def lines(counters: str, status: str = "passed", tokens=TOK, extra=()):
    out = [f"T64BENCH,E2E_TOK,case=p5_steady,rep=0,i={i},id={t},crc={c},start=1,end=2" for i, t, c in tokens]
    return out + list(extra) + [f"T64BENCH,X5_WCHECK,case=p5_steady,rep=0,{counters}", f"STATUS,heldout_x5_v6,{status}"]


CLEAN = "packs=1280,cmds=15360,cpu_mismatch=0,sig_mismatch=0,rereads=0,recovered=0,fail=0,inject=0"
CODE = "packs=1280,cmds=15360,cpu_mismatch=0,sig_mismatch=1,rereads=1,recovered=1,fail=0,inject=1"
SIG = "T64BENCH,X5_WCHECK_SIG,case=p5_steady,rep=0,n=0,idx=24,got=aa,want=bb"


def test_clean_and_code_cells_match_the_registered_rows():
    assert r.check_cell("clean", r.parse_cell(lines(CLEAN)), TOK) == []
    assert r.check_cell("code", r.parse_cell(lines(CODE, extra=[SIG])), TOK) == []


def test_wrong_counter_token_or_status_is_reported():
    assert any("sig_mismatch" in b for b in r.check_cell("clean", r.parse_cell(lines(CODE)), TOK))
    bad_tok = [(0, 4682, "00000000")] + TOK[1:]
    assert "tokens differ from the production oracle" in r.check_cell("clean", r.parse_cell(lines(CLEAN, tokens=bad_tok)), TOK)
    assert any("status" in b for b in r.check_cell("clean", r.parse_cell(lines(CLEAN, status="failed")), TOK))
    assert r.check_cell("clean", r.parse_cell([]), TOK) == ["no X5_WCHECK counters line"]


def test_persist_needs_the_unrecoverable_record_first():
    c = "packs=1254,cmds=15035,cpu_mismatch=0,sig_mismatch=1,rereads=1,recovered=0,fail=1,inject=2"
    good = r.parse_cell(lines(c, status="failed", tokens=[], extra=["ERROR,X5_STEP,step=wcheck_unrecoverable_cmd,idx=24,pass=125,try=2", SIG]))
    assert r.check_cell("persist", good, TOK) == []
    hidden = r.parse_cell(lines(c, status="failed", tokens=[], extra=["ERROR,X5_STEP,step=wcheck_sig_got,idx=24,v=aa", SIG]))
    assert any("first error" in b for b in r.check_cell("persist", hidden, TOK))
