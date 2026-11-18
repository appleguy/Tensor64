"""Verify every buildable benchmarks/n64 C source with main() and libdragon.h installs crash recovery and status screen."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
N64_DIR = REPO_ROOT / "benchmarks" / "n64"

# ROMs that already fail to build on main or are host-only (left untouched, with one-line reason).
UNBUILDABLE_ALLOWLIST: dict[str, str] = {
    "benchmarks/n64/convention_demo_v1/main.c": "fatal error: crash_recovery.h: No such file or directory",
    "benchmarks/n64/heldout_c_moe_v1/main.c": "moe_contract.c:111: error: excess elements in struct initializer [-Werror]",
    "benchmarks/n64/heldout_moe_v3/main.c": "moe_contract.c:133: error: excess elements in struct initializer [-Werror]",
    "benchmarks/n64/heldout_x5_pingpong_v1/main.c": "scripts/build_heldout_x5_pingpong_v1.py: ValueError: e2e_core.h shape contract changed",
    "benchmarks/n64/host/main.c": "native host binary (-DT64_MODEL_NATIVE_HOST=1), not an N64 console ROM",
    "benchmarks/n64/route_locality_fixture_v1/guest.c": "q6_integrated_probe/main.c:243: error: 'T64_BUILD_SHA' undeclared",
    "benchmarks/n64/sol5_stream_ffn/main.c": "e2e_decoder_v1/main.c:281: error: excess elements in struct initializer [-Werror]",
    "benchmarks/n64/test_rsp_epilogue_b1.c": "main() is host-only (#if !defined(N64) && !defined(__N64__)); N64 bench.c calls benchmark_test_rsp_epilogue_b1()",
    "benchmarks/n64/w7_overlap_v1/w7a_main.c": "scripts/build_w7_overlap_v1.py: w7_pipe.h:102: error: no member named 'scale_exp' in 'e_mat'",
    "benchmarks/n64/w7_overlap_v1/w7b_main.c": "scripts/build_w7_overlap_v1.py: w7_pipe.h:102: error: no member named 'scale_exp' in 'e_mat'",
}

_LIBDRAGON_RE = re.compile(r'#include\s*[<"]libdragon\.h[>"]')
_MAIN_RE = re.compile(r"\bmain\s*\(")
_CALL_RE = re.compile(r"\bt64_crash_recovery_install\s*\(\s*\)\s*;")
_STATUS_RE = re.compile(r"\bt64_status_init(?:_mode)?\s*\(")


def test_all_buildable_n64_roms_init_status_screen() -> None:
    missing: list[str] = []
    for path in sorted(N64_DIR.rglob("*.c")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        is_rom_entry = bool(_LIBDRAGON_RE.search(text) and _MAIN_RE.search(text))
        if not is_rom_entry and not _CALL_RE.search(text):
            continue
        if rel in UNBUILDABLE_ALLOWLIST:
            continue
        if not (_CALL_RE.search(text) and _STATUS_RE.search(text)):
            missing.append(rel)

    assert not missing, (
        "C sources with main()+libdragon.h or t64_crash_recovery_install() missing crash recovery or t64_status_init():\n"
        + "\n".join(f"  - {m}" for m in missing)
    )


def test_allowlist_entries_exist_and_have_reasons() -> None:
    for rel, reason in UNBUILDABLE_ALLOWLIST.items():
        assert reason.strip(), f"Empty allowlist reason for {rel}"
        path = REPO_ROOT / rel
        assert path.is_file(), f"Allowlisted file missing: {rel}"
        text = path.read_text(encoding="utf-8", errors="replace")
        assert _CALL_RE.search(text) or (_LIBDRAGON_RE.search(text) and _MAIN_RE.search(text)), (
            f"Allowlisted file no longer matches ROM status screen check: {rel}"
        )
