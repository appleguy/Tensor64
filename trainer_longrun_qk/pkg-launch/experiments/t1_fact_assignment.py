"""Compare the matched QA2 or training span pair on the frozen fact panel."""
import argparse
import csv
import io
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

FORMS = {"primary": "reworded", "held": "held"}
ORDERS = ("bare", "own", "ab", "ba")
CONTEXT = 128
CAP = 40
BINDING_PANEL = "bc931687374e759ad988b6d01e09fa0e3d409589d2428376f9e44cb041919ff7"
# Infra receipts t1-mix-{span128,span2048}-12800-20261229 share this driver
# and the same retained job 1310 parent at step 12288.
SPAN_DRIVER = ("08e0f4ddbd2f2e0f5b12dcc5548f055724ea3d41",
               "df399bfff16144d7f4e6f92b0787d75054201a74634c1923025d2d787a01d5bf")


def read_facts(path, measure, checked):
    raw = checked(path, measure.FACTS_SHA)
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t"))
    if len(rows) != 219 or len(measure.PAIRS) != 43:
        raise ValueError("Expected the frozen 219-row, 43-pair fact panel")
    return rows


def extraction(text, own, other):
    folded = text.casefold()

    def mention(key):
        return bool(re.search(r"(?<!\w)" + re.escape(key.casefold()) + r"(?!\w)", folded))

    found_own, found_other = mention(own), mention(other)
    return dict(exact=folded.strip() == own.casefold(), own_only=found_own and not found_other,
                other_only=found_other and not found_own, both=found_own and found_other)


def score(lm, facts, measure):
    # The final scored token is a label. At most 127 tokens are model inputs.
    lm.max_length = CONTEXT - 1
    gold = [row["answer"] for row in facts]
    data, cases, longest = {}, [], 0
    for form, field in FORMS.items():
        texts = [f"Question: {row[field]}\nAnswer:" for row in facts]
        prompts, keys = measure.statement_inputs(texts, facts, measure.PAIRS)
        sizes = [len(lm.tok_encode(prompt)) for prompt in prompts]
        longest = max(longest, max(sizes))
        if not min(sizes) or longest + CAP > CONTEXT:
            raise ValueError("Supplied prompt and 40-token first line exceed the 128-token budget")

        bare = measure.measure(lm, texts, gold)
        shown = measure.statement_likelihoods(lm, texts, facts)
        lines = measure.read_statements(lm, texts, facts)
        if len(bare) != len(measure.PAIRS):
            raise ValueError("Incomplete bare panel")
        data[form] = dict(bare=bare, statement=shown, extract=lines)
        for i, (row, pair) in enumerate(zip(bare, measure.PAIRS, strict=True)):
            if row["ids"] != pair:
                raise ValueError("Bare pair order changed")
            for j, q in enumerate(pair):
                lp = row["logp"][j]
                cases.append(dict(form=form, order="bare", id=q, pair=list(pair), margin=lp[j] - lp[1-j]))
        for i, (key, lp_row, line, size) in enumerate(zip(keys, shown, lines, sizes, strict=True)):
            if any(row[k] != value for row in (lp_row, line) for k, value in key.items()):
                raise ValueError("Supplied panel identity or order changed")
            length = line["length"]
            capped = line["reason"] == "cap"
            if not 1 <= length <= CAP or (capped and length != CAP) or size + length > CONTEXT:
                raise ValueError("First line violates the fixed token budget")
            j = i % 2
            lp = lp_row["logp"]
            id_, pair = key["id"], key["pair"]
            cases.append(dict(form=form, order=ORDERS[1 + i % 6 // 2], id=id_, pair=list(pair),
                              margin=lp[j] - lp[1-j], capped=capped,
                              **extraction(line["text"], gold[id_], gold[pair[1-j]])))

    likelihoods = 2 * len(cases)
    generations = sum(c["order"] != "bare" for c in cases)
    if (likelihoods, generations) != (1376, 516):
        raise ValueError("Unexpected fact evaluation budget")
    return dict(raw=data, cases=cases, longest_supplied_prompt=longest,
                likelihoods=likelihoods, generated=generations)


def summarize(result):
    cases = result["cases"]
    summary = {}
    for label, orders in [(o, (o,)) for o in ORDERS] + [("both_orders", ("ab", "ba"))]:
        selected = [r for r in cases if r["order"] in orders]
        pairs = {tuple(r["pair"]) for r in selected}
        robust = sorted(pair for pair in pairs if all(r["margin"] > 0 for r in selected
                                                     if tuple(r["pair"]) == pair))
        def counts(rows):
            result = dict(questions=len(rows), strict=sum(r["margin"] > 0 for r in rows),
                          ties=sum(r["margin"] == 0 for r in rows))
            if label != "bare":
                result.update({k: sum(r[k] for r in rows)
                               for k in ("exact", "own_only", "other_only", "both", "capped")})
            return result

        summary[label] = dict(counts(selected), pairs=len(pairs), strict_pairs_both_forms=robust,
                              by_form={form: counts([r for r in selected if r["form"] == form])
                                       for form in FORMS})
    return summary


def compare(base, child, a, b):
    changes = {o: {} for o in (*ORDERS, "both_orders")}
    for order, metrics in changes.items():
        orders = ("ab", "ba") if order == "both_orders" else (order,)
        for key in ("strict",) if order == "bare" else ("strict", "exact", "own_only"):
            def passes(result):
                return {(r["form"], r["order"], r["id"]) for r in result["cases"] if r["order"] in orders
                        and (r["margin"] > 0 if key == "strict" else r[key])}

            old, new = passes(base), passes(child)
            metrics[key] = dict(gained=sorted(new - old), lost=sorted(old - new))
        old = set(a[order]["strict_pairs_both_forms"])
        new = set(b[order]["strict_pairs_both_forms"])
        metrics["strict_pairs_both_forms"] = dict(gained=sorted(new - old), lost=sorted(old - new))
    return changes


def binding_cases(panel):
    rows = [dict(row, order=order) for order in (0, 1) for row in panel.examples(order)]
    keys = {(r["context"], r["subject"], r["swap"], r["order"]) for r in rows}
    expected = {(i, subject, swap, order) for i in range(16)
                for subject in (0, 1) for swap in (0, 1) for order in (0, 1)}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Expected the complete held binding panel")
    return rows


def binding_request(lm, text, prefix, answer):
    joined = text + " " + answer
    ids = lm.tok_encode(joined)
    target = ids[len(prefix):]
    if (not target or ids[:len(prefix)] != prefix or len(ids) > CONTEXT
            or lm.tokenizer.decode(ids, skip_special_tokens=False) != joined):
        raise ValueError("Binding answer lacks an exact, untruncated continuation")
    return None, prefix, target


def binding_summary(cases):
    subjects = [(context, subject) for context in range(16) for subject in (0, 1)
                if all(c["margin"] > 0 for c in cases if (c["context"], c["subject"]) == (context, subject))]
    contexts = [i for i in range(16) if (i, 0) in subjects and (i, 1) in subjects]
    return dict(cases=len(cases), strict=sum(c["margin"] > 0 for c in cases),
                ties=sum(c["margin"] == 0 for c in cases),
                exact=sum(c["exact"] for c in cases), own_only=sum(c["own_only"] for c in cases),
                complete_subjects=subjects, complete_situations=contexts)


def score_binding(lm, rows, smoke=False):
    lm.max_length = CONTEXT - 1
    prompts = [r["prompt"] for r in rows]
    prefixes = [lm.tok_encode(text) for text in prompts]
    longest = max(map(len, prefixes))
    if not min(map(len, prefixes)) or longest + CAP > CONTEXT:
        raise ValueError("Binding prompt and first line exceed the 128-token budget")
    requests = []
    for row, text, prefix in zip(rows, prompts, prefixes, strict=True):
        own, foil = (binding_request(lm, text, prefix, row[key]) for key in ("answer", "foil"))
        if own[2] == foil[2]:
            raise ValueError("Binding answers require two distinct candidate sequences")
        requests.extend((own, foil))
    if smoke:
        longest_idx = max(range(len(rows)), key=lambda i: len(prefixes[i]))
        requests = requests[longest_idx * 2:longest_idx * 2 + 2]
        prompts = [prompts[longest_idx]]
        prefixes = [prefixes[longest_idx]]
        rows = [rows[longest_idx]]
    likelihoods = [lp for lp, _ in lm._loglikelihood_tokens(requests)]
    if len(likelihoods) != len(requests) or not all(map(math.isfinite, likelihoods)):
        raise ValueError("Missing or non-finite binding likelihood")
    cap = 1 if smoke else CAP
    replies = lm.first_line(prompts, cap=cap)
    cases = []
    for i, (row, prefix, reply) in enumerate(zip(rows, prefixes, replies, strict=True)):
        length = len(reply["tokens"]) + int(reply["stop"] is not None)
        if not 1 <= length <= cap or len(prefix) + length > CONTEXT:
            raise ValueError("Binding first line violates the cap")
        own, foil = likelihoods[2 * i:2 * i + 2]
        cases.append(dict(row, answer_logp=own, foil_logp=foil, margin=own - foil,
                          first_line=reply, length=length,
                          **extraction(reply["text"], row["answer"], row["foil"])))
    result = dict(likelihoods=len(likelihoods), generated=len(replies), longest_prompt=longest)
    if not smoke:
        result.update(cases=cases, summary=binding_summary(cases))
    return result


def compare_binding(base, target):
    def key(case):
        return case["id"], case["order"]

    old, new = base["cases"], target["cases"]
    if [key(c) for c in old] != [key(c) for c in new]:
        raise ValueError("Arms differ in binding case identity")
    changes = {}
    for field in ("strict", "exact", "own_only"):
        def passes(rows):
            return {key(c) for c in rows if (c["margin"] > 0 if field == "strict" else c[field])}

        a, b = passes(old), passes(new)
        changes[field] = dict(gained=sorted(b - a), lost=sorted(a - b))
    for field in ("complete_subjects", "complete_situations"):
        a, b = set(base["summary"][field]), set(target["summary"][field])
        changes[field] = dict(gained=sorted(b - a), lost=sorted(a - b))
    return changes


def run(args, measure, shared, facts, engine=None, *, binding_panel=None):
    results = {}
    # Launcher descriptors can be pipes. The shared loader verifies the same
    # bytes against PYRA on both loads, even with a non-seekable source.
    tokenizer = args.tokenizer.read_bytes()
    source = SimpleNamespace(read_bytes=lambda: tokenizer)
    span_checkpoint = getattr(args, "span2048", None)
    binding_rows = binding_cases(binding_panel) if binding_panel is not None else None
    if binding_rows is not None and span_checkpoint is None:
        raise ValueError("The binding panel requires --span2048")
    if span_checkpoint is not None:
        arms = (
            ("span128", 1326, dict(step=12800, branch="span128", checkpoint=args.checkpoint)),
            ("span2048", 1327, dict(step=12800, branch="span2048", checkpoint=span_checkpoint)),
        )
    else:
        arms = (
            ("stock", 1310, dict(step=12288, child=None)),
            ("matched_qa2", 1424, dict(step=12288, child=args.child, reply_arm="matched-qa2",
                                      reply_input="t1-public-chat-qa2-v1",
                                      reply_input_pin=shared.CHAT_ARC_PAIRING)),
        )
    for name, job, binding in arms:
        bound = SimpleNamespace(**(vars(args) | binding | dict(tokenizer=source)))
        lm, identity = shared.load(bound, engine)
        if span_checkpoint is not None:
            if (identity["revision"], identity["source"]) != SPAN_DRIVER:
                raise ValueError(f"Unexpected {name} checkpoint driver")
        else:
            parent = identity if name == "stock" else identity["parent"]
            if (parent["revision"], parent["source"]) != shared.CHAT_PARENT:
                raise ValueError("Expected the verified job 1310 checkpoint")
            if name == "matched_qa2" and parent != results["stock"]["identity"]:
                raise ValueError("Stock and matched QA2 must use the identical parent identity")
        if binding_rows is not None:
            if args.smoke:
                lm.max_length = CONTEXT - 1
                shared.smoke(lm)
            output = score_binding(lm, binding_rows, smoke=args.smoke)
            results[name] = dict(output, job=job, identity=identity)
        elif args.smoke:
            lm.max_length = CONTEXT - 1
            shared.smoke(lm)
            for field in FORMS.values():
                texts = [f"Question: {row[field]}\nAnswer:" for row in facts]
                prompts, _ = measure.statement_inputs(texts, facts, measure.PAIRS)
                longest = max(prompts, key=lambda prompt: len(lm.tok_encode(prompt)))
                if len(lm.tok_encode(longest)) + CAP > CONTEXT:
                    raise ValueError("Prompt exceeds the supplied fact budget")
                measure.statement_likelihoods(lm, texts, facts, measure.PAIRS[:1])
                if len(lm.first_line([longest], cap=1)) != 1:
                    raise ValueError("Missing generation in CPU preflight")
            results[name] = dict(job=job, identity=identity)
        else:
            output = score(lm, facts, measure)
            results[name] = dict(output, job=job, identity=identity, summary=summarize(output))
        if span_checkpoint is not None:
            results[name].update(parent_job=1310, parent_step=12288)
        del lm
    if binding_rows is not None:
        result = dict(arms=results, binding_panel=BINDING_PANEL, context=CONTEXT, first_line_cap=CAP)
        if args.smoke:
            return dict(result, cpu_smoke="passed")
        return dict(result, changes=compare_binding(*results.values()),
                    precision="CUDA BF16 autocast, FP32 log-softmax")
    if args.smoke:
        return dict(arms=results, facts=measure.FACTS_SHA, cpu_smoke="passed")
    a, b = results.values()
    for before, after in zip(a["cases"], b["cases"], strict=True):
        if any(before[k] != after[k] for k in ("form", "order", "id", "pair")):
            raise ValueError("Arms differ in fact case identity")
    return dict(arms=results, changes=compare(a, b, a["summary"], b["summary"]),
                facts=measure.FACTS_SHA, precision="CUDA BF16 autocast, FP32 log-softmax",
                context=CONTEXT, first_line_cap=CAP)


def main(engine=None, binding_panel=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Stock step 12288 or span128 step 12800 with --span2048")
    parser.add_argument("--tokenizer", type=Path, required=True)
    panel = parser.add_mutually_exclusive_group(required=True)
    panel.add_argument("--facts", type=Path)
    panel.add_argument("--binding-panel", action="store_true", help="Use the bundled Engram panel")
    pair = parser.add_mutually_exclusive_group(required=True)
    pair.add_argument("--child", type=Path, help="Matched QA2 child from stock step 12288")
    pair.add_argument("--span2048", type=Path, help="Span2048 step 12800 paired with span128")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--output", type=Path)
    if engine is None:
        parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.binding_panel and (binding_panel is None or args.span2048 is None):
        parser.error("--binding-panel requires a bundled Engram panel and --span2048")
    if args.output and args.output.exists():
        parser.error("Supply a fresh result path")
    if version("lm_eval") != "0.4.12":
        parser.error("Expected lm_eval==0.4.12")

    from experiments import fact_assignment as measure
    from experiments import t1_arc_free, t1_likelihood as shared

    facts = None if args.binding_panel else read_facts(args.facts, measure, t1_arc_free.checked)
    report = run(args, measure, shared, facts, engine,
                 binding_panel=binding_panel if args.binding_panel else None)
    if args.smoke:
        print(json.dumps(report, allow_nan=False))
        return
    with args.output.open("x") as out:
        json.dump(report, out, allow_nan=False)


if __name__ == "__main__":
    main()
