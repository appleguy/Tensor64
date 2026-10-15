#!/usr/bin/env python3
"""Acquire only pinned small public SLM recipe metadata, never weights or bulk datasets."""
import argparse
import hashlib
import json
import pathlib
import urllib.parse
import urllib.request
from datetime import datetime, timezone

MODELS = {
    "pythia70": "EleutherAI/pythia-70m",
    "olmo2_1b": "allenai/OLMo-2-0425-1B",
    "smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
    "mobilellm_r1_140m": "facebook/MobileLLM-R1-140M-base",
    "falcon_h1_tiny_90m": "tiiuae/Falcon-H1-Tiny-90M-Base",
    "granite4_h_350m": "ibm-granite/granite-4.0-h-350m-base",
    "smollm2_nanotron": "HuggingFaceTB/SmolLM2-nanotron-ckpt",
}
DATASETS = {
    "pythia_idxmaps": "EleutherAI/pythia_deduped_pile_idxmaps",
    "smollm_corpus": "HuggingFaceTB/smollm-corpus",
    "olmo_mix": "allenai/olmo-mix-1124",
    "dolmino_mix": "allenai/dolmino-mix-1124",
}
MODEL_FILES = {"README.md", "config.json", "tokenizer_config.json", "generation_config.json"}
NANOTRON_FILES = {
    "135M/final/config.yaml", "135M/final/model_config.json",
    "135M/final/checkpoint_metadata.json",
    "135M/pre-decay/config.yaml", "135M/pre-decay/model_config.json",
    "135M/pre-decay/checkpoint_metadata.json",
}
USER_AGENT = "Tensor64-public-research-metadata/1.0"
# Pinned upstream training recipe files, NOT executed on the acquisition host.
GITHUB_RECIPES = {
    "pythia14": ("EleutherAI/pythia", "a19eecb807ec2c79a39ebf18108816e6ffffc1d5", "models/14M/pythia-14m.yml"),
    "pythia31": ("EleutherAI/pythia", "a19eecb807ec2c79a39ebf18108816e6ffffc1d5", "models/31M/pythia-31m.yml"),
    "pythia70": ("EleutherAI/pythia", "a19eecb807ec2c79a39ebf18108816e6ffffc1d5", "models/70M/pythia-70m.yml"),
    "olmo20": ("allenai/OLMo", "090253dac6688f2532509daa7aa2eb5fae50e956", "configs/tiny/OLMo-20M.yaml"),
    "smollm2_135": ("huggingface/smollm", "438be18dae658a638f3a6976fdf5190bb6d68619", "text/pretraining/smollm2/config_smollm2_135M.yaml"),
    "mobile_r1_train": ("facebookresearch/MobileLLM-R1", "f518dc7e402876fc694a827385ed25de31242905", "pretrain/run_pretrain.sh"),
}

def get(url, cap):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as res:
        data = res.read(cap + 1)
        if len(data) > cap:
            raise ValueError(f"bounded download limit exceeded for {url}")
    return data

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=pathlib.Path, required=True)
    p.add_argument("--max-file-bytes", type=int, default=2_000_000)
    args = p.parse_args()
    if args.max_file_bytes > 4_000_000 or args.max_file_bytes < 10_000:
        p.error("max-file-bytes must be within 10KB to 4MB")
    args.dest.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "tensor64-open-slm-small-repro-assets-v1",
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Public upstream metadata and small configs only; no weights/datasets",
                "models": {}, "datasets": {}}
    for kind, repos in (("models", MODELS), ("datasets", DATASETS)):
        for key, repo in repos.items():
            # Avoid raw content before revision resolution. Dataset inventory includes filenames only.
            try:
                api = "https://huggingface.co/api/" + kind + "/" + repo
                try:
                    meta = json.loads(get(api, 2_000_000))
                except ValueError:
                    if kind != "datasets":
                        raise
                    # Avoid downloading huge file indexes for large datasets.
                    meta = json.loads(get(api + "?expand=sha&expand=cardData", 2_000_000))
                revision = meta["sha"]
                siblings = [x["rfilename"] for x in meta.get("siblings", [])]
                details = {"repo": repo, "revision": revision,
                           "card_license": (meta.get("cardData") or {}).get("license"),
                           "siblings_count": len(siblings), "downloaded": []}
                base = args.dest / key
                base.mkdir(exist_ok=True)
                # A manifest with precise upstream revision, not an unpinned name.
                write_json(base / "hf_release_index.json", details)
                if kind == "models":
                    wanted = NANOTRON_FILES if key == "smollm2_nanotron" else MODEL_FILES
                    for file in sorted(wanted.intersection(siblings)):
                        url = "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + urllib.parse.quote(file, safe="/")
                        try:
                            blob = get(url, args.max_file_bytes)
                        except Exception as file_error:
                            details.setdefault("unavailable", []).append(
                                {"file": file, "reason": f"{type(file_error).__name__}: {file_error}"})
                            continue
                        local = base / file
                        local.parent.mkdir(parents=True, exist_ok=True)
                        local.write_bytes(blob)
                        details["downloaded"].append({"file": file, "bytes": len(blob),
                                                     "sha256": hashlib.sha256(blob).hexdigest(),
                                                     "pinned_url": url})
                write_json(base / "hf_release_index.json", details)
                manifest[kind][key] = details
                print(kind, key, revision[:12], "files", len(details["downloaded"]))
            except Exception as exc:
                # A transient API outage must not discard a prior SHA-verified acquisition.
                cached_path = args.dest / key / "hf_release_index.json"
                cached = json.loads(cached_path.read_text()) if cached_path.exists() else None
                prior = cached.get("downloaded", []) if cached else []
                valid = bool(prior) and all(
                    (args.dest / key / f["file"]).is_file()
                    and hashlib.sha256((args.dest / key / f["file"]).read_bytes()).hexdigest() == f["sha256"]
                    and (args.dest / key / f["file"]).stat().st_size == f["bytes"]
                    for f in prior
                )
                if valid and cached.get("repo") == repo:
                    cached["cache_fallback"] = f"{type(exc).__name__}: {exc}"
                    manifest[kind][key] = cached
                    print("CACHED_SHA_VERIFIED", kind, key, len(prior))
                else:
                    manifest[kind][key] = {"repo": repo, "error": f"{type(exc).__name__}: {exc}"}
                    print("ERROR", kind, key, exc)
    manifest["upstream_training_code"] = {}
    for key, (repo, sha, path) in GITHUB_RECIPES.items():
        url = "https://raw.githubusercontent.com/" + repo + "/" + sha + "/" + path
        try:
            blob = get(url, args.max_file_bytes)
            destination = args.dest / "upstream_training_code" / key / pathlib.Path(path).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(blob)
            manifest["upstream_training_code"][key] = {
                "repository": repo, "revision": sha, "path": path,
                "pinned_url": url, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
            }
            print("code", key, len(blob), "bytes")
        except Exception as exc:
            manifest["upstream_training_code"][key] = {
                "repository": repo, "revision": sha, "path": path,
                "error": f"{type(exc).__name__}: {exc}"}
            print("ERROR code", key, exc)
    write_json(args.dest / "acquisition_manifest.json", manifest)
    print("manifest:", args.dest / "acquisition_manifest.json")
    if any("error" in v for section in ("models", "datasets")
           for v in manifest[section].values()):
        raise SystemExit(2)

if __name__ == "__main__":
    main()
