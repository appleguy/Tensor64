"""Read-only freeze inputs -> SIM-TICK Perfetto Chrome trace; optional MEAS-PHYS overlay.

Never invokes a freeze's main() or writes into event_sim_freezes/ or frozen/.
A freeze consists of a calibration point, SD policy, and router extension,
plus an immutable PI-rate ratio. The traces are predictions, not measurements.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import importlib
import json
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .calibration import calibrate
from .freeze_pifast import scaled
from .perfetto_sim_vs_phys import (
    LANES, SIM_PID, _meta, combine, sim_events,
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


def _verified_capture(fz, directory: Path, pi: str) -> tuple[dict, dict]:
    """Trust MEAS-PHYS labels only for a completed, strict-PASS, ROM-matched run.

    A trace JSON can exist after a failed or partial capture. The verifier's
    emitted JSON is not, by itself, proof that physical measurement passed.
    """
    receipt_path = directory / "run_receipt.json"
    strict_path = directory / "strict.json"
    manifest_path = directory / "manifest.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf8"))
    # Check receipt first. Failed captures often have trace JSON but no
    # strict.json; report the real reason instead of a missing-file error.
    if (receipt.get("status") != "completed"
            or receipt.get("physical_upload_performed") is not True
            or receipt.get("physical_measurement_taken") is not True
            or receipt.get("strict_report") != "strict.json"):
        raise FreezeTraceError(f"capture is not a completed physical run: {directory}")

    strict = json.loads(strict_path.read_text(encoding="utf8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if strict.get("passed") is not True or strict.get("errors"):
        raise FreezeTraceError(f"capture strict verification did not PASS: {directory}")
    cases = set(fz.CASES)
    if not cases.issubset(strict.get("cases", {})):
        raise FreezeTraceError(f"capture strict report missing cases: {directory}")
    if not cases.issubset(manifest.get("case_ids", ())):
        raise FreezeTraceError(f"capture manifest missing cases: {directory}")

    rom = receipt.get("rom_sha256")
    if (not isinstance(rom, str) or len(rom) != 64
            or not rom.startswith(fz.ROMS[pi][1])
            or manifest.get("rom_sha256") != rom):
        raise FreezeTraceError(f"capture ROM does not match {pi} freeze: {directory}")
    fast = bool((manifest.get("pi_fast") or {}).get("enabled"))
    if fast != (pi == "fast"):
        raise FreezeTraceError(f"capture PI mode disagrees with requested {pi}: {directory}")

    measured = {}
    for case in fz.CASES:
        measured[case] = json.loads(
            (directory / "trace" / f"{case}.json").read_text(encoding="utf8")
        )
    provenance = {
        "capture_rom_sha256": rom,
        "capture_receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        "capture_strict_sha256": hashlib.sha256(strict_path.read_bytes()).hexdigest(),
        "capture_verification": "completed physical run, strict PASS, matching ROM and PI mode",
    }
    return measured, provenance


def _safe_output(out: Path) -> Path:
    target = out.resolve()
    for protected in _FORBIDDEN:
        if target == protected.resolve() or target.is_relative_to(protected.resolve()):
            raise FreezeTraceError(f"refusing output in protected directory: {target}")
    # Also protect immutable trees in *any* checkout/worktree, including symlinks.
    parts = target.parts
    if any(parts[i:i+2] in (("codesign", "event_sim_freezes"),
                            ("event_sim", "frozen"))
           for i in range(len(parts) - 1)):
        raise FreezeTraceError(f"refusing output in protected directory: {target}")
    if target.is_file():
        raise FreezeTraceError(f"output must be a directory: {target}")
    return target


def _identifier(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise FreezeTraceError(f"invalid freeze/case/PI identifier: {value!r}")
    return value


def _trace_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n").encode("utf8")


def _put_immutable(path: Path, content: bytes) -> None:
    """Atomic, idempotent output. A repeat may not silently replace evidence."""
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise FreezeTraceError(f"refusing to replace existing different trace: {path}")
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=".perfetto-", suffix=".tmp",
                                         delete=False) as fh:
            temp = Path(fh.name)
            fh.write(content)
        # Hard-link creation is atomic and fails if a second writer won.
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise FreezeTraceError(f"refusing concurrent differing trace: {path}")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class ExportedTrace:
    path: Path
    case: str
    pi: str
    bytes: int
    wall_ms_per_token: float


@dataclass(frozen=True)
class FreezeRun:
    """One already-frozen point estimate. New freeze authors can publish every run in one call."""
    case: str
    pi: str
    prediction: object
    expected_ms: float
    metadata: dict = field(default_factory=dict)


def publish_freeze_runs(freeze: str, runs: list[FreezeRun], out: str | Path, *,
                        captures: dict[str, dict] | None = None,
                        capture_label: str = "capture", capture_pi: str = "fast",
                        capture_provenance: dict | None = None
                        ) -> list[ExportedTrace]:
    """Default writer for NEW Tick freezes: SIM traces + manifest, overlay if capture supplied.

    Call immediately after computing and freezing point predictions, using the same
    Prediction objects. A fresh freeze needs no A2 adapter or post-hoc driver.
    Records are compared with frozen point values BEFORE any files are written.
    """
    dest = _safe_output(Path(out))
    _identifier(freeze)
    if capture_pi not in ("fast", "ctrl"):
        raise FreezeTraceError("capture_pi must be fast or ctrl")
    if not runs:
        raise FreezeTraceError("no frozen SIM-TICK runs supplied")
    docs: dict[str, bytes] = {}
    results: list[ExportedTrace] = []
    for run in runs:
        _identifier(run.case)
        _identifier(run.pi)
        if run.pi not in ("ctrl", "fast"):
            raise FreezeTraceError(f"unsupported PI mode {run.pi}")
        if run.prediction.case != run.case:
            raise FreezeTraceError("prediction case differs from published case")
        reserved = {"source", "freeze", "case", "pi_mode", "tokens",
                    "token_windows", "wall_ms_per_token", "frozen_wall_ms_per_token"}
        if reserved.intersection(run.metadata):
            raise FreezeTraceError("metadata may not override source/provenance labels")
        actual = run.prediction.ms()
        if abs(actual - run.expected_ms) > 0.0001:
            raise FreezeTraceError(
                f"{run.case} {run.pi} SIM-TICK {actual:.6f} ms != "
                f"frozen {run.expected_ms:.6f} ms; refuse mislabelled trace"
            )
        doc = prediction_trace(run.prediction, freeze=freeze, case=run.case, pi=run.pi)
        doc["metadata"].update(run.metadata)
        doc["metadata"]["frozen_wall_ms_per_token"] = run.expected_ms
        filename = f"{freeze}.{run.case}.{run.pi}.sim_tick.json"
        if filename in docs:
            raise FreezeTraceError(f"duplicate case and PI mode: {filename}")
        content = _trace_bytes(doc)
        docs[filename] = content
        results.append(ExportedTrace(dest / filename, run.case, run.pi, len(content), actual))
        if captures is not None and run.pi == capture_pi:
            if run.case not in captures:
                raise FreezeTraceError(f"missing MEAS-PHYS verifier trace: {run.case}")
            for token in (1, 2):
                overlay = combine(
                    run.prediction, captures[run.case], token=token,
                    sim_label=f"{freeze} {run.case} {run.pi} token {token}",
                    meas_label=f"{capture_label} {run.case} token {token}",
                )
                overlay["metadata"].update({"freeze": freeze, "pi_mode": run.pi,
                                            **(capture_provenance or {})})
                filename = f"{freeze}.{run.case}.{run.pi}.token{token}.sim_vs_meas.json"
                docs[filename] = _trace_bytes(overlay)

    manifest = {
        "freeze": freeze,
        "source": "SIM-TICK",
        "capture_source": "MEAS-PHYS" if captures is not None else None,
        "capture_provenance": capture_provenance if captures is not None else None,
        "note": "SIM is a modeled schedule, never physical measured timing.",
        "traces": [
            {"file": name, "bytes": len(content),
             "sha256": hashlib.sha256(content).hexdigest(),
             "sources": (["SIM-TICK", "MEAS-PHYS"] if ".sim_vs_meas." in name
                         else ["SIM-TICK"])}
            for name, content in sorted(docs.items())
        ],
    }
    docs[f"{freeze}.perfetto_manifest.json"] = _trace_bytes(manifest)
    # Validate all collisions up front: no partial replacement of existing artifacts.
    for name, content in docs.items():
        path = dest / name
        if path.exists() and (not path.is_file() or path.read_bytes() != content):
            raise FreezeTraceError(f"refusing to replace existing different trace: {path}")
    dest.mkdir(parents=True, exist_ok=True)
    for name, content in sorted(docs.items()):
        _put_immutable(dest / name, content)
    return results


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
    measured, capture_provenance = ({}, None)
    if capture_dir is not None:
        measured, capture_provenance = _verified_capture(fz, capture_dir, capture_pi)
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
            # Replay exactly these run inputs; the shared publisher emits
            # Perfetto by default and refuses mismatched frozen point values.
            prediction = TokenSim(c, policy, stage_check=False, extension=ext).run()
            pending.append(FreezeRun(
                case, pi, prediction, expected[case][pi]["wall_ms_per_token"],
                {"pi_rate_sha256": digest, "pi_ratio_fast_to_ctrl": ratio,
                 "router_forced_at": forced_at, "calibration_inputs": inputs},
            ))
    return publish_freeze_runs(
        name, pending, dest, captures=measured if capture_dir is not None else None,
        capture_label=capture_dir.name if capture_dir is not None else "capture",
        capture_pi=capture_pi, capture_provenance=capture_provenance,
    )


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
