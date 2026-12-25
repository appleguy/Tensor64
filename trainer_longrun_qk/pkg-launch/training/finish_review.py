"""Local companion to the finish comparison. Never selects a parent."""
from collections import defaultdict
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from .chat_data import HELD_SHA, file_digest
from .chat_publish import console_digests
from .finish_chat import FINISHES, read_json
from .finish_scores import parent
from .identity import atomic_json, atomic_write


def require_match(observed, expected):
    for field, value in expected.items():
        if observed.get(field) != value:
            raise ValueError(f"Different or missing {field}")


def console_parent(arm):
    folder = Path(arm)
    identity = parent(arm, folder, folder / "resolved.json")
    _, digest = console_digests(identity, folder / "model.npz")
    held = read_json(folder / "held.json")
    require_match(held, dict(export_sha256=identity["export_sha256"], panel_sha256=HELD_SHA))
    if not re.fullmatch("[0-9a-f]{32}", held["mlflow_run_id"]):
        raise ValueError("Missing linked held score")
    return dict(**identity, mlflow_run_id=held["mlflow_run_id"], npz_sha256=digest)


def answer_key(config, identity):
    pack = read_json("facts/resolved.json")["data"]["splice"]["overlay_sha256"]
    if read_json(config["panel"])["pack_sha256"] != pack:
        raise ValueError("Question panel does not describe the facts branch")
    return dict(arm=identity["arm"], export_sha256=identity["export_sha256"],
                mlflow_run_id=identity["mlflow_run_id"], npz_sha256=identity["npz_sha256"],
                pack_sha256=pack, panel_sha256=file_digest(config["panel"]),
                scorer_sha256=file_digest(config["reader"]))


def reader(config, action, inputs, output):
    request = output.with_suffix(".input.json")
    atomic_json(request, inputs)
    subprocess.run([config["reader_python"], "-I", "-B", config["reader"],
                    action, request.resolve(), output.resolve()], check=True)
    return read_json(output)


def score_answers(config, arm, folder):
    key = answer_key(config, console_parent(arm))
    request = dict(**key, panel=config["panel"], answers=config["answers"],
                   npz=str(Path(arm, "model.npz").resolve()))
    # Preserve earlier panels if a local reader or an export changes.
    cache_root = (Path(os.environ["ANSWERS_OUTPUT_ROOT"]) / "actual-pack" / arm
                  if "ANSWERS_OUTPUT_ROOT" in os.environ else folder)
    cache = cache_root / key["panel_sha256"] / key["scorer_sha256"] / key["npz_sha256"]
    score = reader(config, "score", request, cache / "score.json")
    require_match(score, key)
    atomic_json(folder / "answers.json", score)


def paired_answers(config, scores, parents):
    for arm in FINISHES:
        require_match(scores[arm], answer_key(config, parents[arm]))
    request = dict(scores, reviews=config.get("reviews", {}))
    result = reader(config, "pair", request, Path("review/paired.json"))
    for arm in FINISHES:
        require_match(result["identities"][arm], answer_key(config, parents[arm]))
    if not all(Path(result[k]).is_file() for k in ("report", "changed_answers")):
        raise ValueError("Missing local answer report or changed replies")
    result["reviews"] = {arm: file_digest(path) for arm, path in request["reviews"].items()}
    return result


def doc_pair(scores):
    arrays = []
    for arm in FINISHES:
        path = Path("review", arm, "doc128.npz")
        if file_digest(path) != scores[arm]["npz_sha256"]:
            raise ValueError("Document artifact differs from linked score")
        with np.load(path, allow_pickle=False) as z:
            arrays.append({k: z[k] for k in ("window_sha", "targets", "eos_targets", "nll", "eos_nll")})
        if (any(v.shape != (8192,) for v in arrays[-1].values())
                or not all(np.isfinite(v).all() for v in arrays[-1].values())):
            raise ValueError("Expected 8,192 finite doc128 observations")
    main, facts = arrays
    for key in ("window_sha", "targets", "eos_targets"):
        if not np.array_equal(main[key], facts[key]):
            raise ValueError(f"Document pair differs in {key}")
    counts = main["targets"] - main["eos_targets"]
    losses = [r["nll"] - r["eos_nll"] for r in arrays]
    n = len(counts)
    total = int(counts.sum())
    if n < 2 or total <= 0 or np.any(counts < 0):
        raise ValueError("No paired non-EOS document targets")
    means = {arm: float(loss.sum() / total) for arm, loss in zip(FINISHES, losses)}
    delta = means["facts"] - means["main"]
    # Paired ratio estimator. Different windows can have different target counts.
    residual = losses[1] - losses[0] - delta * counts
    se = float(residual.std(ddof=1) * np.sqrt(n) / total)
    return dict(nats=means, delta=delta, paired_se=se, windows=n, targets=total,
                pins=scores["main"]["pins"])


def transfer_interval(left, right, keys):
    """Bootstrap the paired hit difference by subject, keeping all its items together."""
    clusters = defaultdict(list)
    for key in keys:
        a, b = left[key], right[key]
        clusters[a["subject"]].append((b["hit"] - b["swapped"]) - (a["hit"] - a["swapped"]))
    if len(clusters) < 2:
        return None
    sums, counts = np.array([(sum(v), len(v)) for v in clusters.values()]).T
    rng = np.random.default_rng(1)
    samples = []
    for _ in range(40):
        draw = rng.integers(0, len(sums), size=(250, len(sums)))
        samples.extend(100 * sums[draw].sum(1) / counts[draw].sum(1))
    return np.percentile(samples, [2.5, 97.5]).tolist()


def trial_pair(scores):
    left, right = (scores[arm]["rows"] for arm in FINISHES)
    if not left or left.keys() != right.keys():
        raise ValueError("Unmatched trial items")
    groups = defaultdict(list)
    for key, a in left.items():
        b = right[key]
        require_match(b, {k: a[k] for k in ("subject", "partner", "relation", "split")})
        for group in (a["split"], a["split"] + "/" + a["relation"]):
            groups[group].append(key)
    results = {}
    for group, keys in groups.items():
        estimates = {}
        for arm in FINISHES:
            rows = [scores[arm]["rows"][k] for k in keys]
            estimates[arm] = dict(
                net_pp=100 * sum(r["hit"] - r["swapped"] for r in rows) / len(rows),
                loss_gain=sum(r["loss_gain"] for r in rows) / len(rows))
        results[group] = dict(items=len(keys), subjects=len({left[k]["subject"] for k in keys}),
                              interval95_pp=transfer_interval(left, right, keys),
                              delta_loss_gain=estimates["facts"]["loss_gain"] - estimates["main"]["loss_gain"],
                              delta_pp=estimates["facts"]["net_pp"] - estimates["main"]["net_pp"],
                              **estimates)
    return dict(pins=scores["main"]["pins"], unpaired=scores["main"]["unpaired"], splits=results)


def reword_result(folder, identity):
    try:
        log = (folder / "mlflow.txt").read_text()
        inputs = (folder / "INPUTS.txt").read_text()
        lines = (folder / "metrics.txt").read_text().splitlines()
    except FileNotFoundError:
        return None
    if (f"score_log: reword200 -> run {identity['mlflow_run_id']} (linked)" not in log
            or not re.search(rf"^{identity['npz_sha256']}\s+.+\.npz$", inputs, re.M)):
        return None
    metrics = dict(line.split("=", 1) for line in lines if "=" in line)
    if "all.reworded.free_right" in metrics:
        return dict(free=float(metrics["all.reworded.free_right"]), report=str(folder / "report.md"))
    return None


def fixed_results(comparison, parents):
    everyday, reword = {}, {}
    for arm, parent_id in parents.items():
        result = comparison[arm]
        require_match(result, {k: parent_id[k] for k in ("export_sha256", "training_run_id", "mlflow_run_id")})
        require_match(result, dict(panel_sha256=HELD_SHA))
        daily = result["everyday"]
        require_match(daily, {k: parent_id[k] for k in ("export_sha256", "npz_sha256", "mlflow_run_id")})
        everyday[arm] = dict(free=daily["q98_metrics"]["plain.free_right"],
                             ends=daily["long_metrics"]["everyday.ends"], summary=daily["summary"])
        folder = Path(daily["summary"]).parent / "reword"
        if linked := reword_result(folder, parent_id):
            reword[arm] = linked
    return dict(everyday98=everyday, reword219=reword,
                held_net_pp={arm: comparison[arm]["net_points"] for arm in FINISHES},
                everyday_delta_pp=everyday["facts"]["free"] - everyday["main"]["free"])


def render(result):
    lines = ["# Parent review", "", "Facts minus main. Positive transfer favors facts. Lower loss is better.", ""]
    for arm, p in result["parents"].items():
        run = p["mlflow_run_id"]
        if arm in result["links"]:
            run = f"[{run}]({result['links'][arm]})"
        lines.append(f"- {arm} · export {p['export_sha256']} · MLflow {run}")
    lines += ["", "Fixed held panel · net hits in percentage points"]
    for group, main in result["held_net_pp"]["main"].items():
        facts = result["held_net_pp"]["facts"][group]
        lines.append(f"- {group} · main {main:.2f}, facts {facts:.2f}, change {facts-main:+.2f}")
    lines += ["", f"Everyday 98 free answers · {result['everyday_delta_pp']:+.2f} percentage points"]
    for arm in FINISHES:
        day = result["everyday98"][arm]
        lines.append(f"- {arm} · {day['free']:.2f}% hits · {day['ends']:.2f}% self-ending · [suite]({day['summary']})")
        if arm in result["reword219"]:
            reword = result["reword219"][arm]
            lines.append(f"- {arm} · [reworded 219]({reword['report']}) · {reword['free']:.2f}% free hits")
    if "answers" in result:
        answers = result["answers"]
        net = answers["transfer"]["net_own_minus_swapped"]
        three = answers["all_three"]
        lo, hi = net["interval_95"]
        lines += ["", f"Friday transfer · {100*net['difference']:+.2f} net percentage points "
                  f"(paired 95% interval {100*lo:+.2f} to {100*hi:+.2f})",
                  f"Coverage · {answers['coverage']}", f"Exclusions · {answers['exclusions']}"]
        for arm, counts in three["counts"].items():
            rates = answers["transfer"]["arms"][arm]
            lines.append(f"- {arm} · {rates['own']:.2%} own, {rates['swapped']:.2%} swapped"
                         f" · {counts['joint']}/{three['denominator']} hit and stopped on all three"
                         f" · {counts['strict']} confirmed strict · {counts['unchecked']} unchecked")
        joint = three["pair_joint"]
        lo, hi = joint["interval_95"]
        lines += [f"Joint difference {joint['difference']:+.2%} (paired 95% interval {lo:+.2%} to {hi:+.2%}).",
                  f"[Changed replies]({answers['changed_answers']}) · [Answer readout]({answers['report']})"]
        if answers.get("strict_review_queue"):
            lines.append(f"[Review copies and contradictions]({answers['strict_review_queue']})")
    if "doc128" in result:
        doc = result["doc128"]
        lines += ["", f"Float doc128 · {doc['delta']:+.6f} nats per non-EOS target "
                  f"± {doc['paired_se']:.6f} paired SE over {doc['windows']} windows"]
    for key in ("facts", "games"):
        if key in result:
            lines += ["", f"Float {key} · {result[key]['unpaired']} unpaired items excluded"]
            for group, values in result[key]["splits"].items():
                if "/" not in group:
                    lines.append(f"- {group} · {values['items']} matched · {values['delta_pp']:+.2f} net points"
                                 f" · change in swapped minus own loss {values['delta_loss_gain']:+.4f}")
    lines += ["", "Review the proposed +10 point fresh-question gain alongside all-three improvement,"
              " everyday retention and a doc128 increase of at most 0.005 nats.",
              "See review.json for matched identities, relation results and intervals.",
              "", "## Missing or separate evidence", ""]
    lines.extend(f"- {name} · {reason}" for name, reason in result["gaps"].items())
    lines += ["", "Author · Tensor64 finish review · operator session ID unavailable"]
    return "\n".join(lines) + "\n"


def report(config):
    parents = {arm: console_parent(arm) for arm in FINISHES}
    for key in ("export_sha256", "training_run_id", "mlflow_run_id"):
        if parents["main"][key] == parents["facts"][key]:
            raise ValueError(f"Both arms have the same {key}")
    gaps = {"typed30": "separate sampled review", "integer_doc128": "float scorer only"}
    links = {}
    if config.get("mlflow_runs"):
        links = {arm: config["mlflow_runs"].rstrip("/") + "/" + p["mlflow_run_id"]
                 for arm, p in parents.items()}
    result = dict(parents=parents, links=links, gaps=gaps,
                  **fixed_results(read_json("comparison.json"), parents))
    if len(result["reword219"]) < 2:
        gaps["reword219"] = "missing linked suite metrics"
    for key in ("answers", "doc128", "facts", "games"):
        try:
            scores = {arm: read_json(Path("review", arm, key + ".json")) for arm in FINISHES}
            if key == "answers":
                result[key] = paired_answers(config, scores, parents)
                if any(r["unchecked"] for r in result[key]["all_three"]["counts"].values()):
                    gaps["strict"] = "positive triples await copy and contradiction review"
                continue
            for arm, score in scores.items():
                require_match(score, {k: v for k, v in parents[arm].items() if k != "npz_sha256"})
            require_match(scores["facts"], dict(pins=scores["main"]["pins"]))
            result[key] = doc_pair(scores) if key == "doc128" else trial_pair(scores)
        except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
            gaps[key] = str(exc)
    markdown = render(result)
    atomic_json(Path("review/review.json"), result)
    atomic_write(Path("review/review.md"), markdown.encode())
