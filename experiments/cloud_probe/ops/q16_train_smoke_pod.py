#!/usr/bin/env python3
"""Dry-run-first Q16 trainer portability smoke driver; one pod per live invocation."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shlex
import signal
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import community_watcher as cw  # noqa: E402
import pod_lifecycle as pl  # noqa: E402
import q9b_cache_pod as q9b  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
LEDGER = REPO / "docs/research_notes/ULTRA_DECISION_LEDGER.md"
AUTH_TEXT = "Same smoke on two different card models to see cross-GPU spread; both deleted right after; counts toward the $40 total."
DATA_ROOT = Path("/Volumes/NVM/Tensor64-Data/q16_root_20261024")
TRAINER_DIR = DATA_ROOT / "trainer_dir_16k"
EXPORT_DIR = DATA_ROOT / "export"
TUNING_DIR = DATA_ROOT / "tuning"
STAGING = TRAINER_DIR / "STAGING.json"
WORK = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/q16_smoke_pod")
RESULTS = WORK / "results"
STATE = Path("/Volumes/NVM/AI_Agent_Runtime/state/runpod")
SPEND = STATE / "q16_train_smoke_spend.json"
LAUNCH_LOG = STATE / "launch_log.jsonl"
IDENTITY_LOG = STATE / "q16_train_smoke_identity.jsonl"
CAP_TOTAL = 6.0
PRICE_CEIL = 1.00
POD_HOURS = 3.0
CLOUD = os.environ.get("T64_POD_CLOUD", "COMMUNITY").upper()  # SECURE per owner selector 10-24 14:4x "Secure Cloud, same caps"
KEY = CLOUD.lower()
SSH_WAIT_S = int(os.environ.get("T64_SSH_WAIT_S", 480))  # 10-24: 150 s deleted a fresh pod still pulling its image (ledger 0e2922d7 follow-up)
MIN_GB = 24
MIN_CUDA = (12, 8)
IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
ARCH = '{"d_model":512,"n_heads":8,"n_kv_heads":2,"head_dim":64,"n_physical_layers":5,"loops":1,"shared_ffn_hidden":1536,"use_moe":false,"use_engram":false}'
TRAINER = Path("experiments/t64_quality/train_t64cs.py")
DATA_FILES = [*(f"train_{i:04d}.bin" for i in range(9)), "export_manifest.json", "val.bin"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_spend(path: Path = SPEND) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {"total_usd": 0.0, "used_gpu_ids": [], "runs": []}


def check_authority(ledger: Path = LEDGER, spend_path: Path = SPEND) -> None:
    if AUTH_TEXT not in ledger.read_text(encoding="utf-8"):
        raise RuntimeError("authority option text missing verbatim from ledger")
    record = load_spend(spend_path)
    if float(record.get("total_usd", 0)) >= CAP_TOTAL:
        raise RuntimeError(f"$6.00 smoke spend cap already reached (${record['total_usd']:.4f})")


def cuda_at_least(version: str, minimum: tuple[int, int] = MIN_CUDA) -> bool:
    try:
        parts = tuple(int(x) for x in version.split(".")[:2])
        return parts >= minimum
    except (AttributeError, ValueError):
        return False


def pick_card(catalog: dict, used_gpu_ids: set[str] | None = None):
    used = used_gpu_ids or set()
    options = []
    for gpu in catalog.get("gpus", []):
        gid = gpu.get("id")
        price = (gpu.get("price") or {}).get(KEY)
        if (not gpu.get(KEY) or gpu.get("availability") in (None, "NONE") or not gid
                or gid == "unknown" or gid in used or (gpu.get("memory") or 0) < MIN_GB
                or price is None or not 0 < price <= PRICE_CEIL):
            continue
        cuda = [c.get("version") for c in gpu.get("cudaVersions", [])
                if c.get("available") and cuda_at_least(c.get("version"))]
        if cuda:
            options.append((gid, float(price), sorted(cuda, key=lambda v: tuple(int(x) for x in v.split(".")), reverse=True)))
    return min(options, key=lambda x: (x[1], x[0])) if options else None


def local_import_closure(repo: Path = REPO, roots: list[Path] | None = None) -> list[Path]:
    """Find repository-local Python modules reachable from the entrypoint via static imports."""
    queue = list(roots or [repo / TRAINER])
    found: set[Path] = set()
    while queue:
        path = queue.pop().resolve()
        if path in found or not path.is_file() or not path.is_relative_to(repo.resolve()):
            continue
        found.add(path)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parent = list(path.relative_to(repo).with_suffix("").parts[:-1])
                    if path.name == "__init__.py":
                        parent = list(path.relative_to(repo).parent.parts)
                    base = parent[: max(0, len(parent) - node.level + 1)]
                    if node.module:
                        base.extend(node.module.split("."))
                    prefix = ".".join(base)
                else:
                    prefix = node.module or ""
                if prefix:
                    modules.append(prefix)
                modules.extend(f"{prefix}.{alias.name}".strip(".") for alias in node.names if alias.name != "*")
            for mod in modules:
                parts = mod.split(".")
                candidate = repo.joinpath(*parts).with_suffix(".py")
                package = repo.joinpath(*parts, "__init__.py")
                if candidate.is_file():
                    queue.append(candidate)
                elif package.is_file():
                    queue.append(package)
    return sorted(found, key=lambda p: str(p.relative_to(repo.resolve())))


def tokenizer_path(staging: dict, override: str | None = None) -> Path:
    expected = staging.get("tokenizer", {}).get("sha256")
    candidates = [Path(override)] if override else []
    candidates += [TRAINER_DIR / "tokenizer.json", EXPORT_DIR / "tokenizer.json", WORK / "tokenizer.json"]
    for candidate in candidates:
        if candidate.is_file():
            if expected and sha(candidate) != expected:
                raise RuntimeError(f"tokenizer SHA mismatch: {candidate}")
            return candidate.resolve()
    raise RuntimeError("Q16 tokenizer JSON is missing from public staging paths; set T64_Q16_TOKENIZER to the SHA-matching JSON")


def build_bundle(repo: Path = REPO, work: Path = WORK) -> tuple[Path, dict[str, str]]:
    files = local_import_closure(repo)
    sums = {str(p.relative_to(repo.resolve())): sha(p) for p in files}
    work.mkdir(parents=True, exist_ok=True)
    readme = work / "README.md"
    if not readme.exists():
        readme.write_text("Scratch bundles and SHA manifests for the Q16 cloud portability smoke. Rebuildable; not durable evidence.\n")
    bundle = work / "code_bundle.tar"
    with tarfile.open(bundle, "w") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(repo.resolve())))
    manifest = work / "code_sha256.json"
    manifest.write_text(json.dumps(sums, indent=2, sort_keys=True) + "\n")
    (work / "code_sha256.txt").write_text("\n".join(f"{digest}  {name}" for name, digest in sums.items()) + "\n")
    (work / "code_bundle.sha256").write_text(f"{sha(bundle)}  code_bundle.tar\n")
    return bundle, sums


def build_data_manifest(tokenizer: str | None = None, trainer_dir: Path = TRAINER_DIR,
                        export_dir: Path = EXPORT_DIR, tuning_dir: Path = TUNING_DIR,
                        staging_path: Path = STAGING) -> tuple[dict, Path]:
    stage = json.loads(staging_path.read_text(encoding="utf-8"))
    manifest = {}
    for name in DATA_FILES:
        path = (tuning_dir / name) if name == "val.bin" else (trainer_dir / name)
        if name == "export_manifest.json":
            path = export_dir / name
        resolved = path.resolve(strict=True)
        expected = stage.get("files", {}).get(name, {}).get("sha256")
        if expected is None or sha(resolved) != expected:
            raise RuntimeError(f"data SHA mismatch or absent staging SHA: {name}")
        manifest[name] = {"path": str(resolved), "sha256": expected, "bytes": resolved.stat().st_size}
    tok = tokenizer_path(stage, tokenizer or os.environ.get("T64_Q16_TOKENIZER"))
    manifest["tokenizer.json"] = {"path": str(tok), "sha256": stage["tokenizer"]["sha256"], "bytes": tok.stat().st_size}
    return manifest, tok


def create_body(gpu: str, cuda: list[str], card_index: int) -> dict:
    return {"name": f"t64-q16-smoke-card{card_index}-{time.strftime('%Y%m%d-%H%M')}", "cloud": CLOUD,
            "gpu": {"id": gpu, "count": 1, "allowedCudaVersions": cuda}, "image": IMAGE, "disk": 60,
            "ports": ["22/tcp"], "startSsh": True}


def remote_command(data_dir: str = "/workspace/q16/data", save_dir: str = "/workspace/q16/run") -> str:
    tok = f"{data_dir}/tokenizer.json"
    args = ["python", "experiments/t64_quality/train_t64cs.py", "--data-dir", data_dir, "--data-format", "raw",
            "--tokenizer", tok, "--save-dir", save_dir, "--arch", ARCH, "--optimizer", "adamw", "--lr", "0.001",
            "--lr-schedule", "cosine", "--warmup", "100", "--steps", "40", "--batch-size", "124", "--seq-len", "256",
            "--grad-accum", "1", "--seed", "1996", "--finite-guard", "abort", "--log-every", "10",
            "--mix", "fineweb=1.0", "--no-persona-eval"]
    return " ".join(shlex.quote(x) for x in args)


def data_manifest_text(manifest: dict) -> str:
    return "\n".join(f"{meta['sha256']}  {name}" for name, meta in sorted(manifest.items())) + "\n"


def precreate_budget_ok(spent_usd: float, next_price: float) -> bool:
    return 0 < next_price <= PRICE_CEIL and next_price * POD_HOURS <= CAP_TOTAL - spent_usd + 1e-9


def dry_run(tokenizer: str | None = None) -> dict:
    check_authority()
    bundle, code_sums = build_bundle()
    try:
        files, tok = build_data_manifest(tokenizer)
        missing = []
    except RuntimeError as exc:
        if "Q16 tokenizer JSON is missing" not in str(exc):
            raise
        stage = json.loads(STAGING.read_text(encoding="utf-8"))
        files = {}
        for name in DATA_FILES:
            path = (TUNING_DIR / name) if name == "val.bin" else (TRAINER_DIR / name)
            if name == "export_manifest.json":
                path = EXPORT_DIR / name
            resolved = path.resolve(strict=True)
            expected = stage.get("files", {}).get(name, {}).get("sha256")
            if expected is None or sha(resolved) != expected:
                raise RuntimeError(f"data SHA mismatch or absent staging SHA: {name}")
            files[name] = {"path": str(resolved), "sha256": expected, "bytes": resolved.stat().st_size}
        files["tokenizer.json"] = {"path": None, "sha256": stage["tokenizer"]["sha256"], "bytes": None, "available": False}
        tok = None
        missing = [str(exc)]
    data_manifest = WORK / "data_sha256.txt"
    data_manifest.write_text("\n".join(f"{meta['sha256']}  {name}" for name, meta in sorted(files.items()) if meta.get("path")) + "\n")
    record = load_spend()
    body = create_body("<selected from catalog>", ["12.8"], 1)
    output = {"status": "input_required" if missing else "ready", "missing_inputs": missing,
              "code_bundle": str(bundle), "code_files": code_sums, "data_manifest": str(data_manifest),
              "data_files": files, "create_body_template": body, "exact_remote_command": remote_command(),
              "nothing_created": True, "spend_record_total_usd": record.get("total_usd", 0.0),
              "tokenizer": str(tok) if tok else None}
    print(json.dumps(output, indent=2, sort_keys=True))
    (WORK / "dry_run.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    return output


def add_spend(usd: float, gpu: str, card_index: int, path: Path = SPEND, ok: bool = False) -> None:
    record = load_spend(path)
    record["total_usd"] = round(float(record.get("total_usd", 0)) + usd, 4)
    record.setdefault("used_gpu_ids", []).append(gpu)
    record.setdefault("runs", []).append({"ts": time.strftime("%FT%T%z"), "gpu_id": gpu,
                                             "card_index": card_index, "usd": round(usd, 4), "ok": ok})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def verify_delete(api, pod_id: str, attempts: int = 8, pod_name: str = "") -> bool:
    return pl.terminate_and_poll(api, pod_id, pod_name=pod_name, attempts=attempts, delay_s=2.0)


def run_live(card_index: int, api=None, tokenizer: str | None = None) -> dict:
    if card_index not in (1, 2):
        raise ValueError("card-index must be 1 or 2")
    check_authority()
    record = load_spend()
    used = set(record.get("used_gpu_ids", []))
    if any(int(r.get("card_index", 0)) == card_index and r.get("ok") for r in record.get("runs", [])):
        raise RuntimeError(f"card-index {card_index} already recorded")
    if card_index == 2 and not any(int(r.get("card_index", 0)) == 1 and r.get("ok") for r in record.get("runs", [])):
        raise RuntimeError("card-index 1 must run before card-index 2")
    bundle, code_sums = build_bundle()
    data_files, tok = build_data_manifest(tokenizer)
    api = api or cw.Api(cw.KEY_FILE.read_text().strip())
    status, catalog = (api.catalog() if CLOUD == "COMMUNITY"
                       else api.call("GET", f"/catalog/gpus?include=AVAILABILITY&product=POD&cloud={CLOUD}"))
    if status != 200:
        raise RuntimeError(f"catalog unavailable ({status})")
    pick = pick_card(catalog, used)
    if pick is None:
        raise RuntimeError("no in-stock unused qualifying card model")
    gpu, price, cuda = pick
    remaining = CAP_TOTAL - float(record.get("total_usd", 0))
    estimate = price * POD_HOURS
    if not precreate_budget_ok(float(record.get("total_usd", 0)), price):
        raise RuntimeError(f"next pod estimate ${estimate:.2f} exceeds remaining ${remaining:.2f}")
    if price > PRICE_CEIL or (catalog_gpu := next(g for g in catalog["gpus"] if g["id"] == gpu)).get("memory", 0) < MIN_GB:
        raise RuntimeError("catalog selection violated price or VRAM policy")
    check_authority()
    body = create_body(gpu, cuda, card_index)
    pod_name = body.get("name", f"q16-smoke-{card_index}")
    deadline_ts = time.time() + POD_HOURS * 3600
    pl.record_intent(
        pod_name=pod_name,
        deadline_ts=deadline_ts,
        tool="q16_train_smoke_pod.py",
        meta={"gpu": gpu, "cuda": cuda, "card_index": card_index},
    )
    status, response = api.call("POST", "/pods", body)
    if status not in (200, 201) or not response.get("id"):
        raise RuntimeError(f"pod create failed ({status})")
    pod_id, start = response["id"], time.time()
    pl.record_created(
        pod_name=pod_name,
        pod_id=pod_id,
        deadline_ts=deadline_ts,
        tool="q16_train_smoke_pod.py",
        meta={"gpu": gpu, "cuda": cuda, "card_index": card_index},
    )
    outcome, report = "failed", {"pod_id": pod_id, "gpu_id": gpu, "price_per_hour": price, "card_index": card_index}
    try:
        LAUNCH_LOG.parent.mkdir(parents=True, exist_ok=True)
        with LAUNCH_LOG.open("a") as f:
            f.write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "create", "pod": pod_id,
                                "gpu": gpu, "usd_per_h": price, "tool": "q16_train_smoke_pod.py"}) + "\n")
        pod = {}
        host = port = None
        ssh_deadline = min(start + SSH_WAIT_S, start + POD_HOURS * 3600)
        while time.time() < ssh_deadline:
            status, pod = api.pod(pod_id)
            direct = (pod.get("ssh") or {}).get("direct") if status == 200 else None
            if direct and pod.get("status") == "RUNNING":
                host, port = direct.get("host"), direct.get("port")
                if host and port:
                    break
            time.sleep(min(8, max(0, ssh_deadline - time.time())))
        if not host or not port:
            raise RuntimeError("pod did not expose direct SSH before wait limit")
        if not cuda_at_least(str(pod.get("cudaVersion", ""))):
            raise RuntimeError("pod CUDA version below 12.8 or identity unavailable")
        fp = q9b.fingerprint(gpu, pod)
        if q9b.fp_known_bad(fp) or q9b.fp_bad_identity(fp):
            raise RuntimeError(f"known-bad host fingerprint: {fp}")
        ident = q9b.host_identity(host, port)
        ident.update(pod_id=pod_id, gpu_id=gpu, fingerprint=fp)
        bad_hosts = json.loads(cw.BAD_HOSTS.read_text()) if cw.BAD_HOSTS.exists() else {}
        bad_key = f"{ident.get('egress_ip')}|{fp}"
        if bad_key in bad_hosts or ident.get("egress_ip") in bad_hosts:
            raise RuntimeError(f"known-bad host: {bad_key}")
        IDENTITY_LOG.parent.mkdir(parents=True, exist_ok=True)
        with IDENTITY_LOG.open("a") as f:
            f.write(json.dumps(ident) + "\n")
        if ident.get("compute_mode") not in (None, "Default") or not ident.get("matmul_ok"):
            raise RuntimeError("CUDA identity/matmul probe failed")
        RESULTS.mkdir(parents=True, exist_ok=True)
        results_readme = RESULTS / "README.md"
        if not results_readme.exists():
            results_readme.write_text("Reports and pulled logs for the two-card Q16 trainer portability smoke.\n")
        run_dir = RESULTS / f"card{card_index}-{gpu.split()[-1]}-{int(start)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "README.md").write_text("Q16 cloud portability smoke artifacts; generated by q16_train_smoke_pod.py.\n")
        local_stage = WORK / f"upload-card{card_index}"
        local_stage.mkdir(parents=True, exist_ok=True)
        for name, meta in data_files.items():
            src = Path(meta["path"])
            target = local_stage / name
            target.write_bytes(src.read_bytes())
            if sha(target) != meta["sha256"]:
                raise RuntimeError(f"local staging SHA mismatch: {name}")
        (local_stage / "DATA_SHA256SUMS").write_text(data_manifest_text(data_files))
        mkdir_result = cw.rssh(host, port, "mkdir -p /workspace/q16/code /workspace/q16/data /workspace/q16/run", 60)
        if mkdir_result.returncode:
            raise RuntimeError("remote workspace directory creation failed")
        for src, remote in [(bundle, "/workspace/q16/code_bundle.tar"), (WORK / "code_sha256.txt", "/workspace/q16/code_sha256.txt"),
                            (WORK / "code_bundle.sha256", "/workspace/q16/code_bundle.sha256")]:
            cw.sh(["scp", *cw.ssh_opts(), "-P", str(port), str(src), f"root@{host}:{remote}"], 1800)
        cw.sh(["scp", "-r", *cw.ssh_opts(), "-P", str(port), str(local_stage) + "/.", f"root@{host}:/workspace/q16/data/"], 1800)
        setup = ("set -e; mkdir -p /workspace/q16/code /workspace/q16/data /workspace/q16/run; cd /workspace/q16; "
                 "sha256sum -c code_bundle.sha256; tar xf code_bundle.tar -C code; cd code; sha256sum -c ../code_sha256.txt; "
                 "cd ../data; sha256sum -c DATA_SHA256SUMS; cd /workspace/q16; python3 -m venv .venv; . .venv/bin/activate; "
                 "python -m pip install --upgrade pip; python -m pip install --no-cache-dir -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128; python -m pip install --no-cache-dir -q numpy tokenizers transformers==5.20.2 zstandard; "
                 "python -c 'import torch,numpy,tokenizers,transformers; assert torch.cuda.is_available(); print(\"IMPORT_OK\",torch.__version__,torch.version.cuda)'" )
        setup_timeout = int(POD_HOURS * 3600 - (time.time() - start))
        if setup_timeout <= 0:
            raise RuntimeError("pod three-hour runtime budget exhausted during identity/setup")
        setup_result = cw.rssh(host, port, setup, min(3600, setup_timeout))
        (WORK / f"setup-card{card_index}.log").write_text((setup_result.stdout or "") + "\n--STDERR--\n" + (setup_result.stderr or ""))
        if "IMPORT_OK" not in setup_result.stdout:
            raise RuntimeError("isolated venv CUDA torch import check failed")
        remote = "cd /workspace/q16/code && . /workspace/q16/.venv/bin/activate && " + remote_command("/workspace/q16/data", "/workspace/q16/run")
        run_start = time.time()
        run_timeout = int(POD_HOURS * 3600 - (time.time() - start) - 60)
        if run_timeout <= 0:
            raise RuntimeError("insufficient time remains for training within the three-hour pod limit")
        result = cw.rssh(host, port, remote, run_timeout, check=False)
        elapsed = time.time() - run_start
        if elapsed > POD_HOURS * 3600:
            raise RuntimeError("pod runtime exceeded three-hour limit")
        cw.sh(["scp", *cw.ssh_opts(), "-P", str(port), f"root@{host}:/workspace/q16/run/progress.jsonl", str(run_dir / "progress.jsonl")], 300, check=False)
        (run_dir / "stdout.log").write_text((result.stdout or "") + (result.stderr or ""))
        rows = []
        progress = run_dir / "progress.jsonl"
        if progress.exists():
            rows = [json.loads(line) for line in progress.read_text().splitlines() if line.strip()]
        report.update({"cuda": pod.get("cudaVersion"), "driver": ident.get("driver"),
                       "torch": next((line.split()[1] for line in setup_result.stdout.splitlines() if line.startswith("IMPORT_OK")), None),
                       "tok_s": [r.get("tok_s") for r in rows], "peak_gb": [r.get("gpu_peak_gb") for r in rows],
                       "losses": {str(r.get("step")): r.get("loss") for r in rows if r.get("step") in (10, 20, 30, 40)},
                       "minutes_billed": round((time.time() - start) / 60, 2), "usd": round((time.time() - start) / 3600 * price, 4),
                       "returncode": result.returncode, "result_dir": str(run_dir), "code_sha256": code_sums})
        outcome = "completed" if result.returncode == 0 else "failed"
        return report
    finally:
        billed = min(POD_HOURS, (time.time() - start) / 3600) * price
        report.setdefault("minutes_billed", round((time.time() - start) / 60, 2))
        report.setdefault("usd", round(billed, 4))
        try:
            deleted = verify_delete(api, pod_id, pod_name=body.get("name", ""))
        except Exception as exc:
            deleted = False
            report["delete_error"] = repr(exc)
        try:
            add_spend(billed, gpu, card_index, ok=outcome == "completed")
        except Exception as exc:
            report["spend_log_error"] = repr(exc)
        try:
            LAUNCH_LOG.parent.mkdir(parents=True, exist_ok=True)
            with LAUNCH_LOG.open("a") as f:
                f.write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "delete", "pod": pod_id,
                                    "gpu": gpu, "card_index": card_index, "approx_cost_usd": round(billed, 4),
                                    "verified_absent": deleted, "outcome": outcome}) + "\n")
        except Exception as exc:
            report["launch_log_error"] = repr(exc)
        report["deleted_and_absent"] = deleted
        if not deleted:
            outcome = "failed"
            report["delete_error"] = "pod still listed after delete request"
        report["outcome"] = outcome
        RESULTS.mkdir(parents=True, exist_ok=True)
        results_readme = RESULTS / "README.md"
        if not results_readme.exists():
            results_readme.write_text("Reports and pulled logs for the two-card Q16 trainer portability smoke.\n")
        dest = RESULTS / f"card{card_index}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        dest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--live", action="store_true")
    parser.add_argument("--card-index", type=int, choices=(1, 2))
    parser.add_argument("--tokenizer")
    args = parser.parse_args(argv)
    if args.dry_run:
        try:
            output = dry_run(args.tokenizer)
        except Exception as e:
            print(f"DRY_RUN_BLOCKED: {e}", file=sys.stderr)
            return 2
        return 0 if output.get("status") == "ready" else 2
    if args.card_index is None:
        parser.error("--live requires --card-index {1,2}")
    report = run_live(args.card_index, tokenizer=args.tokenizer)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("outcome") == "completed" and report.get("deleted_and_absent") else 1


if __name__ == "__main__":
    raise SystemExit(main())
