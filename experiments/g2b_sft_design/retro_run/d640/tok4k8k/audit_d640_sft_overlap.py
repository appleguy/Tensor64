"""Check sealed D640 panel text against exact retained SFT records (offline).

Use named files pinned by the CE/KD recipe and ABI v2. Emit aggregates only.
This detects exact/normalized reuse, not semantic or pretraining leakage.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

HERE = Path(__file__).parent
PANELS = {
    "fixed95_references.jsonl": ("fixed95", "question", "neutral_reference", 95),
    "panel391.jsonl": ("panel391", "prompt", "answer", 391),
}
MIN_CONTAINED_BYTES = 32


def pinned(path, want):
    data = path.read_bytes()
    if sha256(data).hexdigest() != want:
        raise ValueError(f"unexpected digest: {path.name}")
    return data


def records(data):
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def normalized(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def retained_turns(data):
    seen = set()
    rows, accepted, blank, wrong_end = 0, 0, 0, 0
    pool = []
    sources = Counter()
    for row in records(data):
        rows += 1
        rid = row["record_id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError("missing or duplicate SFT record identity")
        seen.add(rid)
        flag = row.get("accepted_for_training", True)
        if type(flag) is not bool:
            raise ValueError("malformed accepted flag")
        if not flag:
            continue  # Mirrors the default loader's eligibility rule.
        accepted += 1
        source = row.get("source_family")
        if not isinstance(source, str) or not source:
            raise ValueError("missing source family")
        sources[source] += 1
        turns = row["turns"]
        if (not isinstance(turns, list) or not turns or
                any(not isinstance(t, list) or len(t) != 2 for t in turns)):
            raise ValueError("missing or malformed SFT turns")
        system = turns[0][0] == "system"
        dialogue = turns[system:]
        if not dialogue or len(dialogue) % 2:
            raise ValueError("malformed SFT dialogue")
        for i, (role, body) in enumerate(turns):
            expected = "system" if i == 0 and system else ("assistant" if (i - system) % 2 else "user")
            if role != expected:
                raise ValueError("SFT dialogue not alternating")
            if isinstance(body, str):
                if role == "user" and not normalized(body):
                    blank += 1
                if body:
                    pool.append((role, body, normalized(body)))
                continue
            if (role != "assistant" or not isinstance(body, dict) or set(body) != {"text", "think"} or
                    not all(isinstance(v, str) for v in body.values()) or not body["think"].strip()):
                raise ValueError("malformed structured assistant turn")
            # Both segments are supervised by templates._assistant_body. Keep
            # them separate rather than inventing text across a role marker.
            for field in ("text", "think"):
                text = body[field].strip() if field == "think" else body[field]
                if text:
                    pool.append(("assistant_" + field, text, normalized(text)))
        finish = row.get("completion_finished", True)
        if type(finish) is not bool:
            raise ValueError("malformed completion flag")
        wrong_end += not finish
    if not accepted:
        raise ValueError("zero eligible SFT records")
    return {"rows": rows, "eligible_rows": accepted, "blank_user_turns": blank,
            "incomplete_completions": wrong_end, "nonempty_text_fields": len(pool),
            "source_family_labels": dict(sorted(sources.items()))}, pool


def overlap(rows, pool):
    raw_values = {text for _, text, _ in pool}
    normalized_values = {norm for _, _, norm in pool if norm}
    report = Counter(
        fields=0, exact_equal_fields=0, normalized_equal_fields=0,
        checked_containment_fields=0, raw_contained_fields=0, normalized_contained_fields=0,
    )
    for value in rows:
        if not isinstance(value, str) or not normalized(value):
            raise ValueError("sealed panel text is missing")
        norm = normalized(value)
        report["fields"] += 1
        report["exact_equal_fields"] += value in raw_values
        report["normalized_equal_fields"] += norm in normalized_values
        if len(norm.encode("utf-8")) >= MIN_CONTAINED_BYTES:
            report["checked_containment_fields"] += 1
            report["raw_contained_fields"] += any(value in text for _, text, _ in pool)
            report["normalized_contained_fields"] += any(norm in text for text in normalized_values)
    return dict(report)


def audit(train_path, panel_dir):
    recipe = json.loads((HERE / "d640_sealed_kd_recipe.json").read_text())
    abi = json.loads((HERE / "eval_bpb_panel_abi_v2.json").read_text())["arms"][recipe["student"]["vocab"]]
    train_sha = recipe["shared"]["sft_records_sha256"]
    stats, pool = retained_turns(pinned(train_path, train_sha))
    reports = {}
    nb, count = 0, 0
    for file, (panel, q, a, n) in PANELS.items():
        data = records(pinned(panel_dir / file, abi["panel_sha256"][file]))
        if len(data) != n:
            raise ValueError("sealed panel row count drift")
        prompts, answers = [r[q] for r in data], [r[a] for r in data]
        reports[panel] = {"prompt": overlap(prompts, pool), "answer": overlap(answers, pool)}
        count += len(answers)
        nb += sum(len(s.encode("utf-8")) for s in answers)
    if (count, nb) != (abi["rows"], abi["answer_bytes"]):
        raise ValueError("sealed panel totals drift")
    hit = any(report[key] for panel in reports.values() for report in panel.values()
              for key in ("exact_equal_fields", "normalized_equal_fields",
                          "raw_contained_fields", "normalized_contained_fields"))
    return {
        "scope": "named retained SFT records only; excludes pretraining, other corpora and semantic leakage",
        "sft_records_sha256": train_sha, "panel_sha256": abi["panel_sha256"],
        "normalization": "NFC then casefold then whitespace collapse", "unicode_version": unicodedata.unidata_version,
        "min_contained_normalized_bytes": MIN_CONTAINED_BYTES, "panel_rows": count, "panel_answer_bytes": nb,
        "sft_records": stats, "matches_by_panel": reports, "direct_reuse_found": hit,
        "authorizes_training": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_records", type=Path)
    p.add_argument("panel_dir", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.train_records, a.panel_dir), sort_keys=True, indent=2))
