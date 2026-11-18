"""Audit job 37 against its paired, immutable job 35 controls before attribution."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

REFERENCE = "5f9bcf8c4ac814dacd30feebb0688b7d8baa050418bb34f83dbec16ceac311cb"
JOB = "37-lead-engram-order-ablation.sh"
ARMS = ("on", "without_2", "without_3", "muted")
LOSSES = ("text_nll", "eos_nll")
INTERVENTION = ("zero selected retrieved order in both K and V projections; "
                "no retraining; does not bypass table lookup or measure resources")


def audit_order(reference, order, *, story_count=76, text_tokens=15101):
    fields = ("checkpoint", "validation", "tokenizer", "rope_source", "mode", "excluded_overlong")
    if any(reference[field] != order[field] for field in fields) or order["intervention"] != INTERVENTION:
        raise ValueError("changed held-out, checkpoint, or numerical binding")
    prior, current = reference["rows"], order["rows"]
    if len(prior) != story_count or len(current) != story_count:
        raise ValueError("wrong story count")
    if len({r["id"] for r in prior}) != story_count:
        raise ValueError("duplicate story IDs")
    if sum(row["text_tokens"] for row in prior) != text_tokens:
        raise ValueError("wrong label count")
    for a, b in zip(prior, current, strict=True):
        if any(a[k] != b[k] for k in ("id", "text_tokens")):
            raise ValueError("story identities/order or counts changed")
        if any(a[k] != b[k] for k in ("on", "muted")):
            raise ValueError(f"control NLL does not exactly reproduce job 35 at {a['id']}")
        for arm in ARMS:
            losses = b[arm]
            if set(losses) != set(LOSSES) or any(type(x) not in (float, int)
                    or not math.isfinite(x) or x < 0 for x in losses.values()):
                raise ValueError(f"invalid NLL for {arm} at {b['id']}")

    metrics = {}
    for loss, count in zip(LOSSES, (text_tokens, story_count), strict=True):
        ce = {arm: math.fsum(row[arm][loss] for row in current) / count for arm in ARMS}
        # Report removals with the other order intact and additions relative
        # to complete bypass. Keep directions explicit even for negative values.
        metrics[loss] = dict(
            cross_entropy=ce,
            removal_penalty_2=ce["without_2"] - ce["on"],
            removal_penalty_3=ce["without_3"] - ce["on"],
            benefit_2_alone=ce["muted"] - ce["without_3"],
            benefit_3_alone=ce["muted"] - ce["without_2"],
            joint_benefit=ce["muted"] - ce["on"],
            nonadditivity=ce["without_2"] + ce["without_3"] - ce["muted"] - ce["on"],
            removal_worsens_stories={
                str(n): sum(row[f"without_{n}"][loss] > row["on"][loss] for row in current)
                for n in (2, 3)
            },
        )
    return dict(stories=story_count, text_tokens=text_tokens, exact_controls=True,
                scope="teacher forced, matched D640 development panel; not native parity, speed, or architecture",
                metrics=metrics)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "order", "terminal"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--order-sha256", required=True)
    args = parser.parse_args()
    try:
        terminal = args.terminal.read_text()
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ " + re.escape(JOB) + r" rc=0\n", terminal):
            raise ValueError("missing unique successful job 37 terminal receipt")
        prior, order = args.prior.read_bytes(), args.order.read_bytes()
        order_sha = digest(order)
        if digest(prior) != REFERENCE or order_sha != args.order_sha256:
            raise ValueError("artifact differs from independent output pin")
        result = audit_order(json.loads(prior), json.loads(order))
        result.update(reference_sha256=REFERENCE, order_sha256=order_sha)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.exit(2, f"No Engram order attribution: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
