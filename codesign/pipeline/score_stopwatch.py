"""HOST scoring of immutable SIM predictions vs historical unreviewed PHYS.

No parameter fitting. Verify the committed prediction and model bytes BEFORE
opening the capture; retain the historical PHYS acceptance limitations.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import struct
import subprocess

from .validation import ROOT
from .stopwatch_validation import DEST

FREEZE_COMMIT = "d5c638da"
SCORE = "docs/research_notes/2026-10-29_tick_pipeline_score_v1.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def committed_bytes(relative):
    payload = subprocess.check_output(["git", "show", f"{FREEZE_COMMIT}:{relative}"], cwd=ROOT)
    if (ROOT / relative).read_bytes() != payload:
        raise ValueError("frozen bytes changed: " + relative)
    return payload


def model_snapshot(relative):
    # Scoring uses frozen numbers, not the working-tree model. Bind the archived
    # code from that commit so later revisions cannot silently change provenance.
    return subprocess.check_output(["git", "show", f"{FREEZE_COMMIT}:{relative}"], cwd=ROOT)


def score():
    frozen = committed_bytes(DEST)
    bindings = {DEST: hashlib.sha256(frozen).hexdigest()}
    for name in ("cpu", "rsp", "parameters", "probe_trace", "stopwatch_validation"):
        path = f"codesign/pipeline/{name}.py"
        bindings[path] = hashlib.sha256(model_snapshot(path)).hexdigest()
    prediction = json.loads(frozen)
    for row in prediction["cases"]:
        if digest(ROOT / row["source"]) != row["source_sha256"]:
            raise ValueError("source differs from prediction freeze")
    capture = Path(prediction["capture_candidate"])
    hashes = {}
    for line in (capture.parent / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split(None, 1)
        hashes[name.strip()] = sha
    if digest(capture) != hashes["capture.log"]:
        raise ValueError("private capture digest mismatch")
    # Reuse the full fail-closed 108-sample ABBA/oracle/ROM validator.
    analyzer_path = ROOT / "benchmarks/n64/rsp_stopwatch_probe/analyze_log.py"
    spec = importlib.util.spec_from_file_location("stopwatch_analyzer", analyzer_path)
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    analysis = analyzer.analyze(capture, "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED")
    text = capture.read_text()
    samples = [dict(field.split("=", 1) for field in line.split(",")[2:])
               for line in text.splitlines() if line.startswith("T64RSP,SAMPLE,")]
    rows = []
    for row in prediction["cases"]:
        values = [int(s["ticks"]) for s in samples
                  if all(int(s[key]) == row[key] for key in ("fixture", "variant", "tiles"))]
        if not values:
            raise ValueError("missing scored case")
        physical = statistics.median(values)
        delta = row["count_ticks"]-physical
        rows.append({"case": row["case"], "evidence": "SIM vs PHYS / UNCLEAN / historical capture UNREVIEWED",
                     "prediction_count_ticks": row["count_ticks"], "physical_median_count_ticks": physical,
                     "physical_samples": values, "signed_residual_sim_minus_phys_ticks": delta,
                     "signed_error_pct": 100*delta/physical,
                     "pass_case_2pct": abs(100*delta/physical) <= 2})
    total_pred = sum(row["prediction_count_ticks"] for row in rows)
    total_phys = sum(row["physical_median_count_ticks"] for row in rows)
    total_pct = 100*(total_pred-total_phys)/total_phys
    elf_checks = []
    bytecheck_path = ROOT / "benchmarks/n64/rsp_stopwatch_probe/bytecheck.json"
    # Historical .json has make/build stdout prepended. Preserve the file and
    # hash its exact bytes; accept only one final named JSON object.
    bytecheck_text = bytecheck_path.read_text()
    marker = '{\n  "evidence": "ASSEMBLED-HOST-NO-GUEST-PROOF"'
    if bytecheck_text.count(marker) != 1:
        raise ValueError("ambiguous historical bytecheck payload")
    bytecheck = json.loads(bytecheck_text[bytecheck_text.index(marker):])
    rom_bytes = (ROOT / "benchmarks/n64/rsp_stopwatch_probe/rsp_stopwatch_probe.z64").read_bytes()
    from .probe_trace import expand_probe
    from codesign.event_sim.rsp_pipe_ares_compare import text_words, backwards
    for entry in bytecheck["variants"]:
        name = entry["name"]
        path = ROOT / f"benchmarks/n64/rsp_stopwatch_probe/obj/rsp_stopwatch_{name}.elf"
        base, words = text_words(path)
        imem = struct.pack(">"+str(len(words))+"I", *words)
        rom_offset = rom_bytes.find(imem)
        if rom_offset < 0 or rom_bytes.find(imem, rom_offset+1) >= 0:
            raise ValueError("current linked IMEM not uniquely bound to attested ROM")
        source = ROOT / f"benchmarks/n64/rsp_stopwatch_probe/rsp_stopwatch_{name}.S"
        program, labels = expand_probe(source.read_text())
        # Linker may append one unreachable NOP to align the final section.
        if base != 0 or len(words)-len(program) not in {0, 1} or any(words[len(program):]):
            raise ValueError("source/linked IMEM instruction count mismatch")
        branch_loops = backwards(base, words)
        if not any(target == labels[".Lbatch_inner_block"]*4 for _, target, _ in branch_loops):
            raise ValueError("source/ELF loop alignment mismatch")
        elf_checks.append({"variant": name, "elf_sha256": digest(path), "historical_elf_sha256": entry["sha256_elf"],
                           "whole_elf_matches_historical_receipt": digest(path) == entry["sha256_elf"],
                           "instruction_words": len(words), "imem_sha256": hashlib.sha256(imem).hexdigest(),
                           "imem_unique_offset_in_attested_rom": rom_offset,
                           "source_count_and_inner_target_match": True})
    return {"evidence": "HOST score / SIM vs historical PHYS / UNCLEAN",
            "frozen_commit": subprocess.check_output(["git", "rev-parse", FREEZE_COMMIT], cwd=ROOT, text=True).strip(),
            "frozen_bindings": bindings, "capture_path": str(capture), "capture_sha256": digest(capture),
            "rom_sha256": analysis["rom_sha256"], "full_capture_validation": {"samples": analysis["samples"], "errors": analysis["errors"], "ordered_ABBA_and_DONE": True},
            "analyzer_sha256": digest(analyzer_path), "historical_bytecheck_sha256": digest(bytecheck_path),
            "historical_bytecheck_format": "make stdout prefix plus one final JSON payload; original bytes preserved",
            "source_elf_checks": elf_checks, "cases": rows,
            "worst_case_abs_error_pct": max(abs(row["signed_error_pct"]) for row in rows),
            "sum_signed_error_pct": total_pct,
            "verdict": "PASS" if all(row["pass_case_2pct"] for row in rows) and abs(total_pct) <= 1.5 else "FAIL",
            "no_tuning": True, "data_status": "UNCLEAN; no training, teacher scoring, distillation or lockbox data used",
            "unscored_initial_M_freeze": "f8c634b8: zero accepted M tile samples; Q6 wrong-value diagnostics excluded",
            "residuals": prediction["residuals"] + [
                "Historical capture remains UNREVIEWED: no console/cart serial, independent clock calibration, temperature or cold repeat",
                "Current whole-ELF hashes differ from old receipt; exact current .text is uniquely embedded in the hash-attested ROM. Source count/loop alignment matched, but no independent every-opcode source encoding proof or new ROM readback",
                "Same-session correlated cases, one fixture; does not validate general CPU, PI, SP, RI, DMEM bank or hazard semantics",
                "Empty64 has one sample, no variance estimate; zero CPU launch/wait point is uncalibrated",
                "Aggregate agreement cannot rescue a failing case or establish a validated microcode ranker"]}


def main():
    destination = ROOT / SCORE
    if destination.exists():
        raise SystemExit("refusing to overwrite score")
    result = score()
    destination.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n")
    print(json.dumps({"path": SCORE, "sha256": digest(destination), "verdict": result["verdict"],
                      "worst_case_abs_error_pct": result["worst_case_abs_error_pct"],
                      "sum_signed_error_pct": result["sum_signed_error_pct"]}))


if __name__ == "__main__":
    main()
