"""Read-only freeze inputs -> SIM-TICK Perfetto Chrome trace; optional MEAS-PHYS overlay.

Never invokes a freeze's main() or writes into event_sim_freezes/ or frozen/.
A freeze consists of a calibration point, SD policy, and router extension,
plus an immutable PI-rate ratio. The traces are predictions, not measurements.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

from .calibration import calibrate
from .freeze_pifast import scaled
from .perfetto_sim_vs_phys import (
    LANES, SIM_PID, _meta, combine, sim_events, write,
)
from .resim import TokenSim
from .router_extension import RouterPlacement, router_calibration
from .trace import TICKS_HZ

# Explicit adapters only. Importing a freeze is safe; executing its main() is NOT.
FREEZES = frozenset(("a2_pifast_v1", "a2_pifast_v2_passend"))
ROOT = Path(__file__).resolve().parents[2]
RATE_FILE = ROOT / "codesign/event_sim/frozen/heldout_pifast_v2_g5l2_prediction.json"
_FORBIDDEN = (
    ROOT / "codesign/event_sim/frozen",
    ROOT / "codesign/event_sim_freezes",
    Path("/Volumes/NVM/AI_Coding_Projects/Tensor64"),
)


class FreezeTraceError(ValueError):
    """Invalid freeze, output location, or missing required provenance."""


def prediction_trace(prediction, *, freeze: str, case: str, pi: str,
                     ticks_hz: int = TICKS_HZ) -> dict:
    """SIM-TICK spans for tokens 1, 2 and 3, relative to token-1 start (microseconds).

    Tick runs exactly four tokens (0 warmup, 1..3 timed). Token 3 has no
    subsequent TOKEN_BEG, so its final window ends at observed-in-SIM TOKEN_END,
    not a fabricated next token start. The first two use true start-to-start periods.
    """
    starts, ends = prediction.token_starts, prediction.token_ends
    if len(starts) != 4 or len(ends) != 4 or ends[3] <= starts[3]:
        raise FreezeTraceError("expected four complete simulated tokens")
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise FreezeTraceError("token starts must be increasing")
    extended = SimpleNamespace(token_starts=[*starts, ends[3]],
                               operation_spans=prediction.operation_spans)
    events = _meta(SIM_PID, f"SIM-TICK predicted: {freeze} {case} {pi}", 0)
    windows = []
    for token in (1, 2, 3):
        spans, length_us = sim_events(extended, token, ticks_hz=ticks_hz)
        shift_us = (starts[token] - starts[1]) * 1e6 / ticks_hz
        for event in spans:
            event["ts"] += shift_us
            event["args"].update({"token": token, "freeze": freeze, "case": case,
                                  "pi_mode": pi})
        events.extend(spans)
        windows.append({"token": token, "start_us": shift_us, "duration_us": length_us,
                        "end_marker": "TOKEN_END" if token == 3 else "next TOKEN_BEG"})
    return {
        "traceEvents": events,
        "displayTimeUnit": "ms",
        "metadata": {
            "source": "SIM-TICK", "freeze": freeze, "case": case, "pi_mode": pi,
            "wall_ms_per_token": prediction.ms(), "tokens": [1, 2, 3],
            "token_windows": windows,
            "calibration_type": "MEAS-PHYS-derived duration medians; event times SIM-TICK",
            "note": "Token 3 is TOKEN_BEG to TOKEN_END, not a steady-state period. "
                    "No physical capture timestamps are used to schedule SIM.",
        },
    }


def sim_from_inputs(calibration, policy: str, extension=None, *,
                    freeze: str, pi: str, stage_check: bool = False) -> tuple[dict, object]:
    """Build a SIM-TICK trace from exactly a freeze's TokenSim run inputs."""
    pred = TokenSim(calibration, policy, stage_check=stage_check,
                    extension=extension).run()
    return prediction_trace(pred, freeze=freeze, case=calibration.case, pi=pi), pred


def _freeze_inputs(name: str):
    if name not in FREEZES:
        raise FreezeTraceError(f"unsupported freeze {name!r}; supported: {', '.join(sorted(FREEZES))}")
    fz = importlib.import_module(f"codesign.event_sim_freezes.{name}.freeze")
    if not RATE_FILE.is_file():
        raise FreezeTraceError(f"missing frozen PI rate source: {RATE_FILE}")
    digest = hashlib.sha256(RATE_FILE.read_bytes()).hexdigest()
    if not digest.startswith(fz.FROZEN_V2_SHA):
        raise FreezeTraceError(f"frozen PI rate SHA mismatch: {digest}")
    ratio = json.loads(RATE_FILE.read_text())["PI_ratio_source"]["empirical_fast_to_ctrl"]
    if not 0.0 < ratio <= 1.0:
        raise FreezeTraceError(f"invalid PI ratio: {ratio}")
    return fz, ratio, digest


def _safe_output(out: Path) -> Path:
    target = out.resolve()
    for protected in _FORBIDDEN:
        if target == protected.resolve() or target.is_relative_to(protected.resolve()):
            raise FreezeTraceError(f"refusing output in protected directory: {target}")
    if target.is_file():
        raise FreezeTraceError(f"output must be a directory: {target}")
    return target


@dataclass(frozen=True)
class ExportedTrace:
    path: Path
    case: str
    pi: str
    bytes: int
    wall_ms_per_token: float


def export_freeze(name: str, out: str | Path, *, capture: str | Path | None = None,
                  capture_pi: str = "fast") -> list[ExportedTrace]:
    """Export four SIM traces. When provided, overlay a real verifier trace on its matching PI mode.

    The capture must contain trace/<case>.json; its timings NEVER calibrate Tick.
    Every output goes under --out, and frozen files are never overwritten.
    """
    dest = _safe_output(Path(out))
    if capture_pi not in ("fast", "ctrl"):
        raise FreezeTraceError("capture_pi must be fast or ctrl")
    fz, ratio, digest = _freeze_inputs(name)
    # Fail closed if current code/calibration no longer reproduces the immutable
    # freeze. A trace with different timing must not impersonate that freeze.
    frozen = json.loads(fz.OUT.read_text(encoding="utf8"))
    expected = frozen["forecast"]
    pinned_inputs = frozen["input_sha256"]
    capture_dir = Path(capture) if capture is not None else None
    measured = {}
    if capture_dir is not None:
        for case in fz.CASES:
            path = capture_dir / "trace" / f"{case}.json"
            measured[case] = json.loads(path.read_text(encoding="utf8"))
    # Validate every calibrated source and forecast before writing anything.
    pending = []
    for case, policy in fz.CASES.items():
        p1 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P1)
        p2 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P2)
        inputs = [str(p) for p in p1.input_paths + p2.input_paths]
        for source in inputs:
            if source not in pinned_inputs or (
                hashlib.sha256(Path(source).read_bytes()).hexdigest() != pinned_inputs[source]
            ):
                raise FreezeTraceError(f"calibration SHA differs from immutable freeze: {source}")
        router = router_calibration(p1, p2)
        for pi, rate in (("ctrl", 1.0), ("fast", ratio)):
            forced_at = "pass_end" if name == "a2_pifast_v2_passend" else "token_end"
            ext = RouterPlacement(router, "defer", forced_at=forced_at)
            c = scaled(p1, rate) if pi == "fast" else p1
            trace, prediction = sim_from_inputs(
                c, policy, ext, freeze=name, pi=pi, stage_check=False,
            )
            expected_ms = expected[case][pi]["wall_ms_per_token"]
            if abs(prediction.ms() - expected_ms) > 0.0001:
                raise FreezeTraceError(
                    f"{case} {pi} SIM-TICK {prediction.ms():.6f} ms != "
                    f"frozen {expected_ms:.6f} ms; refuse mislabelled trace"
                )
            trace["metadata"].update({
                "pi_rate_sha256": digest, "pi_ratio_fast_to_ctrl": ratio,
                "router_forced_at": forced_at, "calibration_inputs": inputs,
                "frozen_wall_ms_per_token": expected_ms,
            })
            pending.append((case, pi, trace, prediction))
    dest.mkdir(parents=True, exist_ok=True)
    results = []
    for case, pi, trace, prediction in pending:
        filename = f"{name}.{case}.{pi}.sim_tick.json"
        path = write(dest / filename, trace)
        results.append(ExportedTrace(path, case, pi, path.stat().st_size,
                                     prediction.ms()))
        if measured and pi == capture_pi:
            # Start-to-start windows only: measured token 3 has no following window.
            for token in (1, 2):
                overlay = combine(
                    prediction, measured[case], token=token,
                    sim_label=f"{name} {case} {pi} token {token}",
                    meas_label=f"{capture_dir.name} {case} token {token}",
                )
                overlay["metadata"]["freeze"] = name
                overlay["metadata"]["pi_mode"] = pi
                write(dest / f"{name}.{case}.{pi}.token{token}.sim_vs_meas.json",
                      overlay)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, choices=sorted(FREEZES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--capture", type=Path, help="optional verifier capture directory")
    parser.add_argument("--capture-pi", choices=("ctrl", "fast"), default="fast")
    args = parser.parse_args(argv)
    try:
        results = export_freeze(args.freeze, args.out, capture=args.capture,
                                capture_pi=args.capture_pi)
    except (FreezeTraceError, FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    for result in results:
        print(f"SIM-TICK {result.case} {result.pi}: {result.wall_ms_per_token:.3f} ms/token "
              f"{result.bytes} bytes {result.path}")
    if args.capture:
        print("MEAS-PHYS overlay: separate labelled processes; tokens 1 and 2 only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
