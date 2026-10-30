#!/usr/bin/env python3
"""Windows-native, single-GPU instruction-teacher comparison for Tensor64 Ultra.

Source-bound authoring plus deterministic student-facing question diagnostics.
Does not train, accept data into a corpus, or claim held-out quality. Raw model
outputs are private; structural checks are not independent factual review.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODELS = [
    ("lfm25_24b_q6", "bartowski/LFM2.5-24B-A2B-GGUF",
     "cdb334405afd7e414745e6c924f1bfdec5e610a4",
     "bartowski-LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-Q6_K.gguf", 21154202016),
    ("nemotron35_30b_iq4", "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
     "f2d3fe3694501008786e81e5f20360cbf715496a",
     "unsloth-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ4_NL.gguf", 21235202112),
]
BASE = pathlib.Path("F:/Tensor64-TeacherEval")
BIN = pathlib.Path("E:/z-tools/llama-b11716-win-cuda12/bin/llama-server.exe")
RESULTS = BASE / "results" / "20261030-v1"
PACKETS = BASE / "packets"
PROBES = BASE / "instruction_teacher_probes_v1.json"
PORT = 18387
SEED = 20261030


def atomic(path, data):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log(*parts):
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), *parts, flush=True)


def http(path, payload=None, timeout=20):
    url = "http://127.0.0.1:%s%s" % (PORT, path)
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as handle:
        return json.loads(handle.read().decode("utf-8"))


def gpu1_used_mib():
    output = subprocess.check_output([
        "nvidia-smi", "-i", "1", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits"], text=True, timeout=20)
    return int(output.strip().splitlines()[0])


def ready_models(timeout_s):
    start = time.monotonic()
    last_report = 0
    while True:
        missing = [(key, size, (BASE / "models" / rel).stat().st_size
                    if (BASE / "models" / rel).exists() else 0)
                   for key, repo, rev, rel, size in MODELS
                   if not (BASE / "models" / rel).exists() or
                   (BASE / "models" / rel).stat().st_size != size]
        if not missing:
            return
        if time.monotonic() - start > timeout_s:
            raise RuntimeError("Model downloads incomplete: %r" % (missing,))
        if time.monotonic() - last_report >= 180:
            log("WAIT_DOWNLOAD", [(a, got, want) for a, want, got in missing])
            last_report = time.monotonic()
        time.sleep(15)


def start_server(path, folder):
    used = gpu1_used_mib()
    if used > 1500:
        raise RuntimeError("GPU1 is occupied (%d MiB), refusing launch" % used)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "1"
    log_file = open(folder / "llama-server.log", "w", encoding="utf-8")
    command = [str(BIN), "-m", str(path), "-c", "8192",
               "-ngl", "99", "--device", "CUDA0", "--split-mode", "none",
               "-np", "1", "--host", "127.0.0.1", "--port", str(PORT),
               "--fit", "off", "--jinja", "--no-webui", "-fa", "on"]
    proc = subprocess.Popen(command, cwd=str(BIN.parent), env=env,
                            stdout=log_file, stderr=subprocess.STDOUT)
    start = time.monotonic()
    while time.monotonic() - start < 300:
        if proc.poll() is not None:
            log_file.flush()
            log_file.close()
            raise RuntimeError("llama-server exited before ready (rc %s)" % proc.returncode)
        try:
            state = http("/health", timeout=3)
            if state.get("status") == "ok":
                return proc, log_file, command
        except Exception:
            pass
        time.sleep(2)
    proc.terminate()
    proc.wait(timeout=20)
    log_file.close()
    raise RuntimeError("llama-server did not become healthy within 300 seconds")


def stop_server(proc, file):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    file.close()


def extract(response):
    msg = response["choices"][0]["message"]
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
    return content, msg.get("reasoning_content")


def packet_checks(text, packet):
    result = {"strict_json": False, "count_exact": False,
              "rows": 0, "source_quote_matches": 0, "source_quote_total": 0,
              "evidence_target_matches": 0, "evidence_target_total": 0,
              "short_answers": 0, "nonfiction_rows_with_evidence": 0, "error": None}
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or set(data) != {"records"} or not isinstance(data["records"], list):
            raise ValueError("expected exactly one records array")
        result["strict_json"] = True
        result["count_exact"] = len(data["records"]) == packet["count"]
        result["rows"] = len(data["records"])
        sources = {s["source_id"]: s for s in packet["sources"]}
        seen = set()
        for row in data["records"]:
            if not isinstance(row, dict):
                continue
            cid = row.get("candidate_id")
            if isinstance(cid, str) and cid.startswith(packet["packet_id"] + "-"):
                seen.add(cid)
            msgs = row.get("messages")
            if not isinstance(msgs, list):
                continue
            assistant = "\n".join(x.get("content", "") for x in msgs
                                  if isinstance(x, dict) and x.get("role") == "assistant")
            if assistant and len(assistant.split()) <= 75:
                result["short_answers"] += 1
            evidence = row.get("evidence") or []
            if row.get("truth_mode") in ("factual", "persona_policy", "scope") and evidence:
                result["nonfiction_rows_with_evidence"] += 1
            if not isinstance(evidence, list):
                continue
            for item in evidence:
                if not isinstance(item, dict):
                    continue
                src = sources.get(item.get("source_id"))
                quote = item.get("quote")
                target = item.get("target_span")
                result["source_quote_total"] += 1
                result["evidence_target_total"] += 1
                if src and isinstance(quote, str) and len(quote) >= 8 and quote in src["text"]:
                    result["source_quote_matches"] += 1
                if isinstance(target, str) and target and target in assistant:
                    result["evidence_target_matches"] += 1
        result["valid_prefix_ids"] = len(seen)
    except Exception as exc:
        result["error"] = "%s: %s" % (type(exc).__name__, exc)
    return result


def evaluate_probe(text, probe):
    checks = {r["name"]: bool(re.search(r["pattern"], text, re.I | re.S))
              for r in probe.get("checks", [])}
    hits = [pattern for pattern in probe.get("avoid", [])
            if re.search(pattern, text, re.I | re.S)]
    return {"id": probe["id"], "category": probe["category"],
            "source_id": probe["source_id"], "checks": checks,
            "avoid_hits": hits, "pass_proxy": bool(checks) and all(checks.values()) and not hits,
            "words": len(text.split())}


def do_request(messages, max_tokens, temp=0.4):
    return http("/v1/chat/completions", {
        "messages": messages, "temperature": temp, "top_p": 0.95,
        "top_k": 40, "seed": SEED, "max_tokens": max_tokens, "stream": False
    }, timeout=900)


def run_model(model):
    key, repo, revision, relative, expected_size = model
    model_path = BASE / "models" / relative
    folder = RESULTS / key
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "STATUS.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("state") == "complete":
        log("SKIP_VERIFIED_COMPLETE", key)
        return
    identity = {"key": key, "repository": repo, "revision": revision,
                "gguf": str(model_path), "bytes": model_path.stat().st_size,
                "sha256": sha256_file(model_path), "architecture": "post-trained"}
    atomic(folder / "MODEL.json", identity)
    atomic(marker, {"state": "starting", "model": key, "completed_packets": 0, "completed_probes": 0})
    log("LOAD", key, identity["sha256"][:16])
    proc = log_file = None
    results = {"model": identity, "packet_scores": {}, "probe_scores": {}, "runtime": {}, "errors": []}
    try:
        proc, log_file, command = start_server(model_path, folder)
        atomic(folder / "LAUNCH.json", {
            "binary": str(BIN), "command": command, "physical_gpu": 1,
            "cuda_visible_devices": "1", "sampling": {"temperature": 0.4,
            "top_p": 0.95, "top_k": 40, "seed": SEED},
            "source_role": "train", "heldout": False})
        results["runtime"]["vram_loaded_mib"] = gpu1_used_mib()
        log("GPU1_LOADED", key, results["runtime"]["vram_loaded_mib"])
        packet_folders = sorted(x for x in PACKETS.iterdir()
                                if x.is_dir() and (x / "packet.json").exists())
        for i, pf in enumerate(packet_folders):
            packet = json.loads((pf / "packet.json").read_text(encoding="utf-8"))
            prompt = (pf / "prompt.txt").read_text(encoding="utf-8")
            t0 = time.monotonic()
            response = do_request([{"role": "user", "content": prompt}], max_tokens=3600, temp=0.4)
            elapsed = round(time.monotonic() - t0, 3)
            text, reasoning = extract(response)
            dest = folder / "packets" / pf.name
            dest.mkdir(parents=True, exist_ok=True)
            atomic(dest / "raw_api.json", response)
            (dest / "final_text.txt").write_text(text, encoding="utf-8")
            check = packet_checks(text, packet)
            check["wall_s"] = elapsed
            check["usage"] = response.get("usage")
            check["timings"] = response.get("timings")
            check["reasoning_separate"] = bool(reasoning)
            atomic(dest / "CHECK.json", check)
            if check["strict_json"]:
                atomic(dest / "response.json", json.loads(text))
            results["packet_scores"][pf.name] = check
            atomic(marker, {"state": "running", "model": key,
                            "completed_packets": i + 1, "completed_probes": 0})
            log("PACKET", key, pf.name, "json", check["strict_json"],
                "evidence", check["source_quote_matches"],
                "/", check["source_quote_total"], "s", elapsed)
        probe_set = json.loads(PROBES.read_text(encoding="utf-8"))
        for i, probe in enumerate(probe_set["probes"]):
            t0 = time.monotonic()
            response = do_request([
                {"role": "system", "content": probe_set["system_prompt"]},
                {"role": "user", "content": probe["prompt"]}], max_tokens=256, temp=0.2)
            text, reasoning = extract(response)
            detail = evaluate_probe(text, probe)
            detail["final_text"] = text
            detail["wall_s"] = round(time.monotonic() - t0, 3)
            detail["usage"] = response.get("usage")
            detail["timings"] = response.get("timings")
            detail["reasoning_separate"] = bool(reasoning)
            results["probe_scores"][probe["id"]] = detail
            atomic(marker, {"state": "running", "model": key,
                            "completed_packets": len(packet_folders), "completed_probes": i + 1})
            log("PROBE", key, probe["id"], "proxy", detail["pass_proxy"])
        for category in ("persona", "education"):
            rows = [r for r in results["probe_scores"].values() if r["category"] == category]
            results["runtime"][category + "_proxy_pass"] = sum(x["pass_proxy"] for x in rows)
            results["runtime"][category + "_total"] = len(rows)
        results["runtime"]["strict_json_packets"] = sum(
            x["strict_json"] and x["count_exact"] for x in results["packet_scores"].values())
        results["runtime"]["total_packets"] = len(results["packet_scores"])
        atomic(folder / "RESULT.json", results)
        atomic(marker, {"state": "complete", "model": key,
                        "completed_packets": len(packet_folders),
                        "completed_probes": len(probe_set["probes"])})
        log("COMPLETE", key, results["runtime"])
    except Exception as exc:
        results["errors"].append("%s: %s" % (type(exc).__name__, exc))
        atomic(folder / "RESULT.json", results)
        atomic(marker, {"state": "failed", "model": key, "error": results["errors"][-1],
                        "completed_packets": len(results["packet_scores"]),
                        "completed_probes": len(results["probe_scores"])})
        log("FAILED", key, results["errors"][-1])
    finally:
        if proc is not None:
            stop_server(proc, log_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-wait-s", type=int, default=10800)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock = RESULTS / "RUNNING.lock"
    try:
        with open(lock, "x", encoding="utf-8") as handle:
            handle.write("pid=%s physical_gpu=1\n" % os.getpid())
    except FileExistsError:
        raise SystemExit("RUNNING.lock already exists; do not launch duplicate")
    try:
        if not BIN.exists() or not PACKETS.joinpath("RUNLIST.json").exists() or not PROBES.exists():
            raise RuntimeError("Missing server executable, frozen packets or preregistered probes")
        log("WAIT_START", "models", len(MODELS), "packets", 8, "probes", 16)
        ready_models(args.download_wait_s)
        log("ALL_MODELS_READY")
        for model in MODELS:
            run_model(model)
        statuses = {m[0]: json.loads((RESULTS / m[0] / "STATUS.json").read_text()) for m in MODELS}
        atomic(RESULTS / "SUMMARY.json", {
            "run_id": "20261030-v1", "gpu_index": 1, "post_trained_only": True,
            "trained_on_results": False, "probe_role": "train-source diagnostic",
            "statuses": statuses,
            "model_manifests": [m[:3] for m in MODELS]})
        log("ALL_FINISHED", {key: v["state"] for key, v in statuses.items()})
    except Exception as exc:
        atomic(RESULTS / "ERROR.json", {"type": type(exc).__name__, "error": str(exc)})
        log("STOPPED", type(exc).__name__, exc)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
