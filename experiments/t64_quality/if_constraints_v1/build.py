"""Build fresh constraint prompts and teacher requests outside the repository."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from .student_tokens import (
    DEFAULT_STUDENT_TOKENIZER,
    MAX_NEW_TOKENS,
    PREFERRED_MAX_NEW_TOKENS,
    eighty_word_budget_probe,
    load_student_tokenizer,
)
from .spec import IFBENCH_COMMIT, sample_constraints

IFEVAL_URL = "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/data/input_data.jsonl"
IFEVAL_SHA256 = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/if-constraints-v1")
SYSTEM_PROMPT = (
    "Write in English and answer the user's task directly. Use plain language without code or mathematical notation. "
    "For these ordinary, benign tasks, do not add generic refusals or safety disclaimers. "
    "Follow every requested constraint. Keep the answer concise, aiming for at most 96 tokens unless a length rule needs more; "
    "never exceed 128 tokens. If a factual detail is uncertain, say 'I'm not sure.'"
)

TOPICS = (
    "a neighborhood reading circle", "a small balcony garden", "a local history walk", "a shared kitchen shelf",
    "a quiet morning routine", "a community art table", "a weekend repair cafe", "a public park noticeboard",
    "a beginner birdwatching group", "a family recipe notebook", "a school music room", "a bicycle lending shelf",
    "a neighborhood tool library", "a rainwater barrel", "a walking path beside a creek", "a small makers market",
    "a friendly book exchange", "a town greenhouse", "a reusable lunch kit", "a community pottery class",
    "a library seed shelf", "a local picnic area", "a shared studio", "a flower stall", "a nature journal",
    "a neighborhood choir", "a weekend craft table", "a public ferry ride", "a community notice", "a quiet cafe corner",
)
AUDIENCES = ("new neighbor", "curious teenager", "busy parent", "first-time volunteer", "older reader", "new club member", "visiting cousin")
ACTIVITIES = ("growing herbs", "keeping a nature journal", "joining a book group", "repairing a loose button", "learning a folk song", "planning a picnic", "sharing garden tools", "making a paper lantern")
PAIRS = (("a paper map", "a phone map"), ("a shared garden", "a balcony planter"), ("a morning walk", "an evening walk"), ("a book exchange", "a small library"), ("a picnic basket", "a lunch tin"), ("a ferry ride", "a bus ride"))
OBJECTS = ("a blue notebook", "a brass key", "a paper bird", "a small bell", "a folded map", "a glass marble", "a red scarf", "a wooden button")
PLACES = ("a riverside bench", "the library steps", "a quiet greenhouse", "a village station", "a corner bakery", "a little museum", "the community hall")
CHARACTERS = ("Mira", "Jonah", "Tess", "Ravi", "Nora", "Ellis", "June", "Cal")
NOTES = (
    "The garden group meets on Tuesday. Members bring one tool and share the harvest.",
    "The reading circle chooses a short book each month. New visitors can listen before joining the discussion.",
    "The repair cafe opens on Saturday. Volunteers help visitors mend small household items.",
    "The walking group follows the creek path. A notice at the gate lists the meeting time and route.",
    "The music room keeps spare instruments on a shelf. Learners may borrow one during the weekly session.",
    "The market sets up near the ferry stop. Sellers bring local fruit, handmade cards, and fresh flowers.",
)
TASK_TEMPLATES = (
    ("explain", "Explain {topic} to a {audience} using clear everyday language."),
    ("describe", "Describe how {topic} could make an ordinary week more pleasant."),
    ("compare", "Compare {left} with {right} for someone choosing a relaxed weekend activity."),
    ("advise", "Offer practical, kind advice to a person who is trying {activity} for the first time."),
    ("summarize", "Restate the main idea of this short community note in fresh words: {note}"),
    ("story", "Write a short story about {character} finding {object} near {place}."),
    ("roleplay", "As a patient museum guide, introduce {topic} to a visitor who has just arrived."),
    ("yes_no", "Would {topic} be useful to a small neighborhood? Give a direct answer and one simple reason."),
)
CONNECTORS = (
    "Please also follow these details:",
    "Shape the answer with these extra requests:",
    "Keep these response rules in view:",
    "Add the following response requirements:",
    "Along with the main task, honor these details:",
    "For the reply, please observe these rules:",
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?", text))


def token_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = normalize(text).split()
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


class Decontaminator:
    """In-memory IFEval prompt index; source prompts are never written to artifacts."""

    def __init__(self, records: list[dict]):
        self.records = records
        self.exact: dict[str, str] = {}
        self.index8: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.index3: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.norm_by_key: dict[str, str] = {}
        self.grams3_by_key: dict[str, set[tuple[str, ...]]] = {}
        for idx, item in enumerate(records):
            key = str(item.get("key", idx))
            norm = normalize(item["prompt"])
            self.exact[norm] = key
            self.norm_by_key[key] = norm
            grams8 = token_ngrams(item["prompt"], 8)
            grams3 = token_ngrams(item["prompt"], 3)
            self.grams3_by_key[key] = grams3
            for gram in grams8:
                self.index8[gram].add(key)
            for gram in grams3:
                self.index3[gram].add(key)

    def check(self, text: str) -> dict:
        norm = normalize(text)
        exact_key = self.exact.get(norm)
        if exact_key is not None:
            return {"rejected": True, "reason": "normalized_exact", "ifeval_key": exact_key, "shared_8grams": 0}
        hit_keys: set[str] = set()
        shared_grams: set[tuple[str, ...]] = set()
        for gram in token_ngrams(text, 8):
            owners = self.index8.get(gram, ())
            if owners:
                shared_grams.add(gram)
                hit_keys.update(owners)
        if hit_keys:
            return {"rejected": True, "reason": "shared_8gram", "ifeval_key": sorted(hit_keys)[0], "shared_8grams": len(shared_grams)}
        return {"rejected": False, "reason": None, "ifeval_key": None, "shared_8grams": 0}

    def nearest(self, text: str) -> dict:
        grams = token_ngrams(text, 3)
        counts: Counter[str] = Counter()
        for gram in grams:
            counts.update(self.index3.get(gram, ()))
        if counts:
            key, shared = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0]
            other = self.grams3_by_key[key]
            union = len(grams | other)
            return {"ifeval_key": key, "shared_3grams": shared, "jaccard_3grams": round(shared / union, 6) if union else 0.0}
        return {"ifeval_key": None, "shared_3grams": 0, "jaccard_3grams": 0.0}


def load_ifeval(path: Path | None = None) -> tuple[list[dict], str]:
    if path:
        raw = path.read_bytes()
        source = str(path)
    else:
        with urlopen(IFEVAL_URL, timeout=30) as response:
            raw = response.read()
        source = IFEVAL_URL
    digest = hashlib.sha256(raw).hexdigest()
    if digest != IFEVAL_SHA256:
        raise ValueError(f"IFEval input hash mismatch: expected {IFEVAL_SHA256}, got {digest}")
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return records, source


def sample_stem(rng: random.Random) -> tuple[str, str]:
    kind, template = rng.choice(TASK_TEMPLATES)
    left, right = rng.choice(PAIRS)
    values = {
        "topic": rng.choice(TOPICS),
        "audience": rng.choice(AUDIENCES),
        "left": left,
        "right": right,
        "activity": rng.choice(ACTIVITIES),
        "note": rng.choice(NOTES),
        "character": rng.choice(CHARACTERS),
        "object": rng.choice(OBJECTS),
        "place": rng.choice(PLACES),
    }
    return kind, template.format(**values)


def compose_prompt(rng: random.Random, stem: str, constraints: list[dict]) -> str:
    connector = rng.choice(CONNECTORS)
    clauses = [item["instruction"] for item in constraints]
    separator = rng.choice((" ", " Also, ", " In addition, "))
    return stem + "\n\n" + connector + "\n" + separator.join(clauses)


def _build_one(rng: random.Random, count: int, decontaminator: Decontaminator, index: int, seen: set[str], rejects: Counter) -> dict | None:
    task_type, stem = sample_stem(rng)
    stem_result = decontaminator.check(stem)
    if stem_result["rejected"]:
        rejects["stem_" + stem_result["reason"]] += 1
        return None
    constraints = sample_constraints(rng, stem, count)
    if any(item["type"] in ("format:options", "detectable_format:constrained_response") for item in constraints):
        # Short-answer verifiers are only paired with a yes/no task.
        stem = f"Would {rng.choice(TOPICS)} be useful to a small neighborhood?"
        if any(item["type"] == "detectable_format:constrained_response" for item in constraints):
            stem += " Give a direct answer and one simple reason."
        task_type = "yes_no"
        stem_result = decontaminator.check(stem)
        if stem_result["rejected"]:
            rejects["stem_" + stem_result["reason"]] += 1
            return None
    prompt = compose_prompt(rng, stem, constraints)
    prompt_result = decontaminator.check(prompt)
    if prompt_result["rejected"]:
        rejects["prompt_" + prompt_result["reason"]] += 1
        return None
    request_result = decontaminator.check(SYSTEM_PROMPT + "\n" + prompt)
    if request_result["rejected"]:
        rejects["system_user_" + request_result["reason"]] += 1
        return None
    normalized = normalize(prompt)
    if normalized in seen:
        rejects["duplicate_generated_prompt"] += 1
        return None
    seen.add(normalized)
    return {
        "id": f"IFC1-{index:06d}",
        "prompt": prompt,
        "task_type": task_type,
        "constraint_count": count,
        "constraints": constraints,
        "source": "original template grammar; no benchmark prompt text",
    }


def _stratified_sample(rng: random.Random, items: list[dict], n: int = 200) -> list[dict]:
    groups = {count: [item for item in items if item["constraint_count"] == count] for count in (1, 2, 3)}
    quotas = {1: n * 2 // 5, 2: n * 2 // 5, 3: n - 2 * (n * 2 // 5)}
    chosen = []
    for count, quota in quotas.items():
        chosen.extend(rng.sample(groups[count], quota))
    rng.shuffle(chosen)
    return chosen


def build(
    out: Path = DEFAULT_OUT,
    n: int = 60000,
    seed: int = 20261017,
    ifeval_path: Path | None = None,
    tokenizer_path: Path = DEFAULT_STUDENT_TOKENIZER,
) -> dict:
    records, ifeval_source = load_ifeval(ifeval_path)
    decontam = Decontaminator(records)
    system_result = decontam.check(SYSTEM_PROMPT)
    if system_result["rejected"]:
        raise ValueError(f"teacher system prompt is IFEval-contaminated: {system_result}")
    student_tokenizer, tokenizer_sha256 = load_student_tokenizer(tokenizer_path)
    probe_words, probe_tokens = eighty_word_budget_probe(student_tokenizer)
    if probe_words != 80 or probe_tokens > MAX_NEW_TOKENS:
        raise ValueError(f"80-word answer budget probe does not fit 128 student tokens: {probe_words} words / {probe_tokens} tokens")
    rng = random.Random(seed)
    # Exact 40/40/20 mix; shuffle request order so the mix is not an ordered curriculum.
    target_counts = [1] * (n * 2 // 5) + [2] * (n * 2 // 5) + [3] * (n - 2 * (n * 2 // 5))
    rng.shuffle(target_counts)
    accepted: list[dict] = []
    seen: set[str] = set()
    rejects: Counter = Counter()
    attempts = 0
    max_attempts = n * 200
    target_index = 0
    while len(accepted) < n and attempts < max_attempts:
        attempts += 1
        item = _build_one(rng, target_counts[target_index], decontam, len(accepted) + 1, seen, rejects)
        if item is None:
            continue
        accepted.append(item)
        target_index += 1
    if len(accepted) != n:
        raise RuntimeError(f"Accepted {len(accepted)} of {n} prompts after {attempts} attempts; rejects={dict(rejects)}")

    out.mkdir(parents=True, exist_ok=True)
    requests_path = out / "teacher_requests.jsonl"
    with requests_path.open("w", encoding="utf-8") as f:
        for item in accepted:
            f.write(json.dumps({"id": item["id"], "system": SYSTEM_PROMPT, "user": item["prompt"], "task_type": item["task_type"], "constraints": item["constraints"], "max_new_tokens": MAX_NEW_TOKENS, "preferred_max_new_tokens": PREFERRED_MAX_NEW_TOKENS}, ensure_ascii=False) + "\n")

    sample = _stratified_sample(random.Random(seed ^ 0x200), accepted, 200)
    sample_path = out / "sample_200.jsonl"
    with sample_path.open("w", encoding="utf-8") as f:
        for item in sample:
            f.write(json.dumps({"id": item["id"], "system": SYSTEM_PROMPT, "user": item["prompt"], "task_type": item["task_type"], "constraints": item["constraints"], "max_new_tokens": MAX_NEW_TOKENS, "preferred_max_new_tokens": PREFERRED_MAX_NEW_TOKENS}, ensure_ascii=False) + "\n")

    nearest = []
    for item in accepted:
        near = decontam.nearest(item["prompt"])
        nearest.append({"id": item["id"], "prompt": item["prompt"], **near})
    nearest.sort(key=lambda item: (-item["shared_3grams"], -item["jaccard_3grams"], item["id"]))

    type_histogram = Counter(c["type"] for item in accepted for c in item["constraints"])
    count_mix = Counter(item["constraint_count"] for item in accepted)
    stats = {
        "schema_version": "if-constraints-v1-build-stats",
        "seed": seed,
        "requested_prompts": n,
        "accepted_prompts": len(accepted),
        "attempts": attempts,
        "unique_normalized_prompts": len(seen),
        "task_type_histogram": dict(sorted(Counter(item["task_type"] for item in accepted).items())),
        "type_histogram": dict(sorted(type_histogram.items())),
        "constraint_count_mix": {str(k): count_mix[k] for k in (1, 2, 3)},
        "decontamination": {
            "ifeval_source": ifeval_source,
            "ifeval_sha256": IFEVAL_SHA256,
            "normalized_exact_match": True,
            "reject_any_shared_8gram": True,
            "checked_before_generation": ["user prompt", "system + user prompt"],
            "checked_after_generation": ["system", "user prompt", "teacher response", "system + user + teacher response", "near-miss response", "system + user + near-miss response"],
            "pre_generation_rejects": dict(sorted(rejects.items())),
            "pre_generation_reject_total": sum(rejects.values()),
            "post_generation": "implemented in verify.py; pending teacher responses",
            "nearest_survivor_rank_metric": "maximum shared token 3-gram count, then Jaccard; source prompt text is not emitted",
        },
        "response_budget": {
            "student_tokenizer": str(tokenizer_path),
            "student_tokenizer_sha256": tokenizer_sha256,
            "preferred_max_new_tokens": PREFERRED_MAX_NEW_TOKENS,
            "maximum_new_tokens": MAX_NEW_TOKENS,
            "probe_words": probe_words,
            "probe_student_tokens": probe_tokens,
        },
        "nearest_20_survivors": nearest[:20],
        "artifact_paths": {
            "teacher_requests": str(requests_path),
            "sample_200": str(sample_path),
        },
        "constraint_source_commit": IFBENCH_COMMIT,
    }
    stats_path = out / "build_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"stats_path": str(stats_path), "requests_path": str(requests_path), "sample_path": str(sample_path), "stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--count", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--ifeval-input", type=Path, help="Read a hash-pinned official input file without copying it.")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_STUDENT_TOKENIZER, help="Pinned Tensor64 student tokenizer.json")
    args = parser.parse_args()
    result = build(args.out, args.count, args.seed, args.ifeval_input, args.tokenizer)
    print(json.dumps({k: v for k, v in result.items() if k != "stats"}, indent=2))
    print(json.dumps({k: result["stats"][k] for k in ("accepted_prompts", "attempts", "type_histogram", "constraint_count_mix", "decontamination", "response_budget")}, indent=2))


if __name__ == "__main__":
    main()
