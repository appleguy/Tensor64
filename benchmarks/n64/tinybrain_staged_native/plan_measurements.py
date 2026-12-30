"""Use measured comparisons for the same build context. Re-solve on drift."""
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess


def _identity(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return subprocess.check_output(["zhash", "-"], text=True, input=encoded).split()[0]


def exported_plan(files):
    """Include every input. Only the path to a separately bound symbol map is local."""
    data = {}
    for name, path in files.items():
        text = Path(path).read_text()
        if name == "placement-policy":
            data[name] = text
        else:
            data[name] = json.loads(text)
            if name == "mixed-issue-plan":
                data[name].pop("linked", None)
    return _identity(data)


def select(table, *, context, forced):
    """Compare decode including STOP, then time to the first prediction."""
    if forced or table["context"] != context:
        return None
    rows = table["programs"]
    if not rows:
        return None
    for row in rows:
        validate_timing(row)
        if not re.fullmatch("[0-9a-f]{64}", row["plan"]):
            raise ValueError("invalid measurement identity")
        if row["ring_issue"] not in ("serial", "lookahead") or row["q4s_backing"] not in ("q", "qi"):
            raise ValueError("unsupported measured program")
    if len({row["plan"] for row in rows}) != len(rows):
        raise ValueError("duplicate measured program")
    return min(rows, key=rank)


def rank(row):
    return Fraction(row["decode_ticks"], row["decisions"]), row["first_ticks"], row["total_ticks"]


def variant_proposal(table, context, variants, *, objective="decode"):
    """Rank matched implementations without transferring elapsed time or addresses."""
    if not table or table["context"] != context:
        return None
    rows = table["programs"]
    if (len(rows) != len(variants) or {r["variant"] for r in rows} != set(variants)
            or len({r["rom"] for r in rows}) != len(rows)
            or len({r["decisions"] for r in rows}) != 1):
        raise ValueError("expected one matched reference per implementation")
    for row in rows:
        validate_timing(row)
    if objective == "answer":
        return min(rows, key=lambda row: (row["total_ticks"], rank(row)))["variant"]
    if objective != "decode":
        raise ValueError("expected answer or decode objective")
    return min(rows, key=rank)["variant"]


def validate_timing(row):
    if not re.fullmatch("[0-9a-f]{64}", row["rom"]):
        raise ValueError("invalid measurement identity")
    if any(type(row[k]) is not int or row[k] <= 0 for k in
           ("decode_ticks", "decisions", "first_ticks", "total_ticks")):
        raise ValueError("invalid elapsed time")
    if row["total_ticks"] < row["first_ticks"] + row["decode_ticks"]:
        raise ValueError("overlapping timing brackets")


def choose_link(links, tables, options, *, observed, split_cache):
    """Select a measured starting geometry. Every candidate keeps its own symbol map."""
    ranked = []
    for link in links:
        key = context(link, options, observed, split_cache)
        menu = compatible(tables, key)
        menu["programs"] = [row for row in menu["programs"] if all(
            options.get(k, "auto") in ("auto", row[k]) for k in ("ring_issue", "q4s_backing"))]
        winner = select(menu, context=key, forced=False)
        if winner:
            ranked.append((rank(winner), link))
    return min(ranked, key=lambda item: item[0])[1] if ranked else links[0]


def head_proposal(tables, context, reference):
    """Choose a scout implementation. No address or timing crosses links."""
    expected = dict(context, sd_profile=reference["sd_profile"])
    candidates = [reference]
    for table in tables:
        target = table["context"]
        if target != dict(expected, symbols=target.get("symbols")):
            continue
        for row in table["programs"]:
            if row.get("paired_rom") != reference["rom"]:
                continue
            if any(row[k] != reference[k] for k in ("decisions", "ring_issue", "q4s_backing")):
                continue
            if row.get("head_strip") not in ("stock", "scheduled"):
                raise ValueError("unknown paired head implementation")
            candidates.append(row)
    winner = select(dict(context=context, programs=candidates), context=context, forced=False)
    return winner.get("head_strip", "stock")


def linked_status(expected, actual):
    """Record exact image reproduction separately from a matching plan."""
    return dict(measured_reference=expected, linked_rom=actual, reproduced=actual == expected,
                measurement_status="matched" if actual == expected else "stale",
                timing_applicable=actual == expected,
                timing_scope="reference workload on the measured hardware and gateware only")


def context(link, options, observed, split_cache):
    return dict(symbols=_identity(Path(link).read_text()), position=options["position"],
                observed=observed, split_cache=split_cache,
                sd_profile=options.get("sd_profile", "ordinary"))


def linked_bundle_identity(bundle, *, reference=None):
    """Return the common context, full plan identity and linked symbol identity."""
    shared, plan, symbols, _ = _linked_bundle_details(bundle, reference=reference)
    return shared, plan, symbols


def _linked_bundle_details(bundle, *, reference=None):
    document = json.loads(bundle.read_text())
    if reference is not None and document.get("reference_rom", reference) != reference:
        raise ValueError("measured reference ROM differs from the linked bundle")
    files = {key: (bundle.parent / path).resolve() for key, path in document["inputs"].items()}
    model = json.loads(files["model-description"].read_text())
    decision = json.loads(files["mixed-issue-plan"].read_text())
    link = (files["mixed-issue-plan"].parent / decision["linked"]).resolve()
    from joint_imem_v8 import load, verify_symbols
    binding = load(files["imem-plan"], model)
    backings = verify_symbols(link.read_text(), binding.strip_backing, binding.q4s_backing)
    if binding.link is None or {key: tuple(span) for key, span in binding.link.items()} != backings:
        raise ValueError("measured bundle requires matching linked IMEM backings")
    session = json.loads(files["session-plan"].read_text())["selected"]
    workload = document.get("workload_info") or {}
    shared = context(link, dict(position=workload.get("position"),
                               sd_profile=session.get("sd_receive", "ordinary")),
                     document.get("observe", False), False)
    symbols = shared.pop("symbols")
    metadata = {key: value for key, value in document.items() if key not in ("inputs", "reference_rom")}
    for key in ("workload", "binding"):
        if key in metadata:
            metadata[key] = json.loads((bundle.parent / metadata[key]).read_text())
    shared.update(schedule=exported_plan({key: path for key, path in files.items() if key != "imem-plan"}),
                  bundle_metadata=_identity(metadata))
    return shared, exported_plan(files), symbols, binding


def select_linked_bundle(table_path, *, objective):
    """Select a measured reference bundle without applying its timing to a build."""
    table = json.loads(table_path.read_text())
    rows = table["programs"]
    variants = {row["variant"] for row in rows}
    if len(variants) < 2 or len(variants) != len(rows):
        raise ValueError("expected multiple distinct measured bundle variants")
    if len({row["plan"] for row in rows}) != len(rows):
        raise ValueError("expected a distinct measured plan for each variant")
    bundles = {}
    bindings = []
    for row in rows:
        bundle = (table_path.parent / row["bundle"]).resolve()
        shared, plan, symbols, binding = _linked_bundle_details(bundle, reference=row["rom"])
        if shared != table["context"]:
            raise ValueError("measured bundle workload or common schedule changed")
        if (plan, symbols) != (row["plan"], row["symbols"]):
            raise ValueError("measured bundle plan or link changed")
        bundles[row["variant"]] = (bundle, row["rom"])
        bindings.append(binding)
    choice = variant_proposal(table, shared, variants, objective=objective)
    bundle, rom = bundles[choice]
    result = dict(variant=choice, objective=objective, measured_reference=rom,
                  timing_scope="reference only")
    if (shared["observed"] and {binding.pages[7] for binding in bindings} == {"q6", "strip"}
            and all(binding.q4s_backing == "qw" and binding.strip_backing == "scheduled"
                    for binding in bindings)):
        result["guest_mode"] = "q6-down-pair"
    return bundle, result


def compatible(tables, context):
    """Only a target explicitly offering both receive rates can choose between them."""
    offered = context["sd_profile"]
    supported = ("ordinary", "step5r2-phase4") if offered == "auto" else (offered,)
    rows, seeds = [], []
    for table in tables:
        profile = table["context"]["sd_profile"]
        if profile not in supported:
            continue
        # Reuse legal feature choices across relinks of the same workload.
        # Prior timings and address assignments never transfer to a new link.
        source = table["context"]
        if source == dict(context, sd_profile=profile):
            rows.extend(dict(row, sd_profile=profile) for row in table["programs"])
        if source == dict(context, sd_profile=profile, symbols=source.get("symbols"),
                          observed=source.get("observed")):
            best = select(table, context=source, forced=False)
            if best:
                seeds.append(dict(best, sd_profile=profile))
    result = dict(context=context, programs=rows)
    if seeds:
        row = min(seeds, key=rank)
        result["seed"] = {k: row[k] for k in ("ring_issue", "q4s_backing", "sd_profile")}
    return result


def solve(producer, *, table, context, options, out, **kwargs):
    forced = options.get("ring_issue", "auto") != "auto" or "q4s_backing" in options
    selected = select(table, context=context, forced=forced) if table else None
    if options.get("sd_profile") == "auto":
        options = dict(options, sd_profile="ordinary")

    def run(directory, params):
        files, audit = producer(out=directory, options=params, **kwargs)
        return files, audit
    rejected = []
    rows = sorted(table["programs"], key=rank) if selected else []
    for i, candidate in enumerate(rows):
        params = dict(options, ring_issue=candidate["ring_issue"])
        # Reconstruct the measured candidate unchanged. The control may
        # encode its original backing by omission in the input document.
        params.pop("issue_model", None)
        params.pop("issue_incumbent", None)
        if "sd_profile" in candidate:
            params["sd_profile"] = candidate["sd_profile"]
        if candidate["q4s_backing"] != "q":
            params["q4s_backing"] = candidate["q4s_backing"]
        files, audit = run(out if not i else out / f"candidate-{i+1}", params)
        if exported_plan(files) == candidate["plan"]:
            audit["measurement"] = dict(applied=True, reference=candidate, rejected=rejected,
                                        candidates=len(rows), objective="mean_decode_then_first",
                                        timing_status="pending_link")
            return files, audit
        rejected.append(candidate["rom"])
    seed = table.get("seed") if table and table["context"] == context else None
    if seed:
        # A single-axis experiment leaves the other compatible features on.
        seed = {k: v for k, v in seed.items() if k == "sd_profile" or options.get(k, "auto") == "auto"}
        features = dict(seed)
        if options.get("issue_model") is not None and "q4s_backing" in features:
            features["issue_incumbent"] = features.pop("q4s_backing")
        options = dict(options, **features)
    files, audit = run(out / "modeled" if rejected else out, options)
    reason = ("forced option" if forced else "generated inputs changed" if rejected else
              "no measurement table" if not table else "no matching build context")
    audit["measurement"] = dict(applied=False, reason=reason, rejected=rejected, context=context,
                                seed=seed, timing_status="unmeasured")
    return files, audit


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
