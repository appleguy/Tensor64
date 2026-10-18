"""Verify teacher responses, emit passing SFT rows and exact-one-violation DPO pairs."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .build import DEFAULT_OUT, Decontaminator, load_ifeval
from .spec import score_constraints
from .student_tokens import DEFAULT_STUDENT_TOKENIZER, MAX_NEW_TOKENS, length_delta, load_student_tokenizer, student_token_count


REFUSAL_PATTERN = re.compile(
    r"(?i)\b(?:as an ai language model|i (?:cannot|can't|won't) (?:help|assist|comply|provide)|"
    r"i am unable to (?:help|assist|provide)|i'm unable to (?:help|assist|provide)|"
    r"i must decline|for safety reasons|due to (?:safety|policy)|policy prevents me)\b"
)
CODE_PATTERN = re.compile(
    r"(?i)(?:```|</?(?:code|pre|script)\b|\b(?:source code|programming language|write code|code snippet|"
    r"python script|javascript code|shell command|command line|api endpoint|json object)\b|"
    r"\b(?:def|class|function)\s+[a-z_]\w*\s*\(|\bimport\s+[a-z_]\w*|\bSELECT\s+.+\s+FROM\b|"
    r"(?:==|!=|<=|>=|=>|->|:=|&&|\|\|))"
)
MATH_PATTERN = re.compile(
    r"(?i)(?:\b(?:mathematics|mathematical|algebra|calculus|geometry|trigonometry|probability|statistics|"
    r"equation|formula|derivative|integral|polynomial|fraction|logarithm|quadratic|factorial|hypotenuse|"
    r"sine|cosine|tangent|calculate|compute|solve for|square root|percentage|numeric notation)\b|"
    r"\d+(?:\.\d+)?\s*[+*/=×÷^]\s*\d+|[∑∫√≈≠≤≥∞∂∀∈∉²³±])"
)
FOREIGN_PHRASE_PATTERN = re.compile(
    r"(?i)\b(?:bonjour|merci beaucoup|comment allez-vous|hola|muchas gracias|buenos días|gracias por|"
    r"guten tag|danke schön|ciao bella|buongiorno|grazie mille|não sei|obrigado pela|je suis|vous êtes|"
    r"ich bin|por favor|lo siento)\b"
)


def make_english_detector():
    """Build the same broad Lingua detector used by the repository's SFT screen."""
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError as exc:
        raise RuntimeError("response verification requires lingua-language-detector==2.2.0") from exc
    languages = "ENGLISH,SPANISH,FRENCH,GERMAN,ITALIAN,PORTUGUESE,DUTCH,RUSSIAN,UKRAINIAN,POLISH,SWEDISH,DANISH,BOKMAL,FINNISH,TURKISH,INDONESIAN,VIETNAMESE,TAGALOG,ARABIC,HINDI,CHINESE,JAPANESE,KOREAN,SWAHILI,AFRIKAANS,ALBANIAN,BASQUE,BOSNIAN,CATALAN,CROATIAN,CZECH,ESPERANTO,ESTONIAN,GREEK,HEBREW,HUNGARIAN,ICELANDIC,IRISH,LATIN,LATVIAN,LITHUANIAN,MALAY,MAORI,PERSIAN,ROMANIAN,SERBIAN,SLOVAK,SLOVENE,SOMALI,THAI,WELSH,YORUBA,ZULU".split(",")
    return LanguageDetectorBuilder.from_languages(*(getattr(Language, name) for name in languages)).with_preloaded_language_models().build()


def response_policy_reason(text: str, detector) -> str | None:
    """Return a conservative reason to exclude non-English/code/math/refusal output."""
    if not text.strip():
        return "empty_response"
    if any(ord(char) > 127 and char.isalpha() for char in text):
        return "non_ascii_language_text"
    if FOREIGN_PHRASE_PATTERN.search(text):
        return "foreign_phrase"
    if REFUSAL_PATTERN.search(text):
        return "refusal_or_safety_boilerplate"
    if CODE_PATTERN.search(text):
        return "code"
    if MATH_PATTERN.search(text):
        return "math"
    if sum(char.isalpha() for char in text) >= 45:
        if detector is None:
            return "language_detector_missing"
        try:
            values = detector.compute_language_confidence_values(text)
        except Exception:
            return "language_detector_error"
        if not values:
            return "language_confidence"
        language = values[0].language
        language_name = getattr(language, "name", str(language).split(".")[-1])
        if language_name != "ENGLISH" or values[0].value < 0.25:
            return "language_confidence"
    return None


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", text)


def _replace_word(text: str, old: str, new: str, count: int = 1, flags: int = re.IGNORECASE) -> str:
    return re.sub(r"\b" + re.escape(old) + r"\b", new, text, count=count, flags=flags)


def _keyword_pattern(raw: str) -> str:
    return raw


def targeted_edits(prompt: str, response: str, constraint: dict) -> list[str]:
    """Produce small candidate edits; the verifier accepts only exact-one failures."""
    type_id, kw = constraint["type"], constraint["kwargs"]
    candidates: list[str] = []
    if type_id == "keywords:existence":
        for value in kw["keywords"]:
            candidates.append(re.sub(r"\b" + re.escape(value) + r"\b", "topic", response, flags=re.IGNORECASE))
            candidates.append(_replace_word(response, value, "bright"))
    elif type_id == "keywords:frequency":
        pattern = _keyword_pattern(kw["keyword"])
        if kw["relation"] == "less than":
            target = int(kw["frequency"])
            add = max(0, target - len(re.findall(pattern, response, re.IGNORECASE)))
            tokens = re.findall(r"\b[A-Za-z]+\b", response)
            for i in range(min(add, len(tokens))):
                candidates.append(_replace_word(response, tokens[i], kw["keyword"], count=1))
            candidates.append(response.rstrip() + (" " + " ".join([kw["keyword"]] * add) if add else " " + kw["keyword"]))
        else:
            values = re.findall(pattern, response, re.IGNORECASE)
            need_remove = max(1, len(values) - int(kw["frequency"]) + 1)
            edited = response
            for value in values[:need_remove]:
                edited = re.sub(pattern, "nearby", edited, count=1, flags=re.IGNORECASE)
            candidates.append(edited)
    elif type_id == "keywords:forbidden_words":
        for value in kw["forbidden_words"]:
            for token in _words(response):
                candidates.append(_replace_word(response, token, value))
    elif type_id == "keywords:letter_frequency":
        letter = kw["letter"].casefold()
        if kw["let_relation"] == "less than":
            target = kw["let_frequency"]
            candidates.append(response + " " + letter * max(1, target))
            for token in _words(response):
                candidates.append(_replace_word(response, token, letter * max(1, target)))
        else:
            edited = response
            needed = max(1, kw["let_frequency"] - response.casefold().count(letter) + 1)
            for _ in range(needed):
                edited = re.sub(letter, "a" if letter != "a" else "o", edited, count=1, flags=re.IGNORECASE)
            candidates.append(edited)
    elif type_id in ("length_constraints:number_words", "count:word_count_range"):
        if type_id == "length_constraints:number_words":
            target, relation = kw["num_words"], kw["relation"]
        else:
            target, relation = kw["max_words"], "range"
        tokens = _words(response)
        if relation == "less than":
            need = max(1, target - len(tokens) + 1)
            candidates.extend([response + " extra" * need])
        elif relation == "range":
            need = max(1, kw["max_words"] - len(tokens) + 1)
            candidates.append(response.rstrip() + " extra" * need)
        else:
            need = max(1, len(tokens) - target + 1)
            if need < len(tokens):
                candidates.append(" ".join(tokens[:-need]))
            else:
                candidates.append("")
    elif type_id == "length_constraints:number_sentences":
        sentences = re.split(r"(?<=[.!?])\s+", response.strip())
        if kw["relation"] == "less than":
            n = max(1, kw["num_sentences"] - len(sentences))
            candidates.append(response.rstrip() + " " + " ".join("One more thought." for _ in range(n)))
        else:
            candidates.append(re.sub(r"[.!?]+\s+", ", ", response, count=max(1, len(sentences) - kw["num_sentences"] + 1)))
    elif type_id == "length_constraints:number_paragraphs":
        candidates.append(re.sub(r"\*\*\*", "---", response, count=1))
    elif type_id == "detectable_format:number_bullet_lists":
        candidates.extend([re.sub(r"(?m)^\s*[-*](?=\s)", " ", response, count=1), response.replace("- ", "", 1)])
    elif type_id == "detectable_format:constrained_response":
        candidates.append(re.sub(r"My answer is (yes|no|maybe)\.", lambda m: "My reply is " + m.group(1) + ".", response, count=1, flags=re.IGNORECASE))
    elif type_id == "detectable_format:number_highlighted_sections":
        candidates.append(re.sub(r"\*([^*\n]+)\*", r"\1", response, count=1))
        candidates.append(re.sub(r"\*\*([^*\n]+)\*\*", r"\1", response, count=1))
    elif type_id == "detectable_format:multiple_sections":
        splitter = kw["section_spliter"]
        candidates.append(re.sub(r"\b" + re.escape(splitter) + r"\s+\d+\b", "Heading", response, count=1))
    elif type_id == "detectable_format:title":
        candidates.append(re.sub(r"<<([^\n]+)>>", r"\1", response, count=1))
    elif type_id == "combination:two_responses":
        candidates.append(response.replace("******", "*****", 1))
    elif type_id == "combination:repeat_prompt":
        repeated = kw["prompt_to_repeat"]
        first = repeated.split()[0] if repeated.split() else ""
        if first:
            candidates.append(_replace_word(response, first, "That", count=1))
    elif type_id == "startend:end_checker":
        phrase = kw["end_phrase"]
        candidates.append(response[:-len(phrase)] + "a different note" if response.casefold().endswith(phrase.casefold()) else response.rstrip() + " not")
    elif type_id == "startend:quotation":
        candidates.append(response.strip().removeprefix('"').removesuffix('"'))
    elif type_id == "change_case:capital_word_frequency":
        for token in re.findall(r"\b[A-Z]{2,}\b", response):
            candidates.append(_replace_word(response, token, token.lower(), flags=0))
    elif type_id == "change_case:english_capital":
        candidates.append(re.sub(r"[A-Z]", lambda m: m.group(0).lower(), response, count=1))
    elif type_id == "change_case:english_lowercase":
        candidates.append(re.sub(r"[a-z]", lambda m: m.group(0).upper(), response, count=1))
    elif type_id == "punctuation:no_comma":
        candidates.append(re.sub(r"\b(\w+)\b", r"\1,", response, count=1))
    elif type_id == "detectable_content:number_placeholders":
        candidates.append(re.sub(r"\[[^\]]*\]", "item", response, count=1))
    elif type_id == "detectable_content:postscript":
        candidates.append(re.sub(r"(?im)^\s*P(?:\s*\.\s*P)?\s*\.\s*S\.?\s*", "Note: ", response, count=1))
    elif type_id == "count:unique_word_count":
        words = _words(response)
        if words:
            candidates.append(" ".join([words[0]] * len(words)))
    elif type_id == "count:conjunctions":
        edits = response
        found = [w for w in re.findall(r"\b(?:and|but|for|nor|or|so|yet)\b", response, re.IGNORECASE)]
        for word in found:
            edits = _replace_word(edits, word, "also", count=1)
            candidates.append(edits)
    elif type_id == "count:numbers":
        matches = list(re.finditer(r"\b\d+\b", response))
        if matches:
            m = matches[0]
            candidates.append(response[:m.start()] + "one" + response[m.end():])
        else:
            candidates.append(response.rstrip() + " 7")
    elif type_id == "sentence:keyword":
        sentences = re.split(r"(?<=[.!?])\s+", response)
        i = kw["N"] - 1
        if i < len(sentences):
            sentences[i] = _replace_word(sentences[i], kw["word"], "topic")
            candidates.append(" ".join(sentences))
    elif type_id == "count:pronouns":
        pronouns = ("I", "me", "we", "us", "you", "he", "him", "she", "her", "it", "they", "them", "my", "our", "your", "his", "their", "this", "that")
        for word in pronouns:
            candidates.append(_replace_word(response, word, "neighbors", count=1))
    elif type_id == "words:repeats":
        words = _words(response)
        if words:
            repeated = words[0]
            need = kw["small_n"] + 1
            for count in range(need, len(words) + 1):
                candidates.append(" ".join([repeated] * count + words[count:]))
    elif type_id == "format:options":
        candidates.append(response.strip() + " perhaps")
        candidates.extend(["perhaps", "not sure"])
    elif type_id == "format:newline":
        lines = response.splitlines()
        if len(lines) > 1:
            lines[0:2] = [lines[0] + " " + lines[1]]
            candidates.append("\n".join(lines))
    elif type_id == "format:title_case":
        candidates.append(re.sub(r"[A-Z]", lambda m: m.group(0).lower(), response, count=1))
    return [candidate for candidate in candidates if candidate != response]


def _is_exact_one_failure(prompt: str, response: str, constraints: list[dict]) -> tuple[bool, list[bool]]:
    scores = score_constraints(prompt, response, constraints)
    return sum(not score for score in scores) == 1, scores


def _select_rejected(system: str, prompt: str, chosen: str, constraints: list[dict], alternatives: list[str], decontam: Decontaminator, tokenizer, detector, decontam_rejects: Counter, policy_rejects: Counter) -> tuple[str, str, str] | None:
    candidates = [(candidate, "teacher_alternative") for candidate in alternatives]
    for constraint in constraints:
        candidates.extend((candidate, "targeted_edit:" + constraint["type"]) for candidate in targeted_edits(prompt, chosen, constraint))
    seen = set()
    for candidate, method in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        candidate_contam = decontam.check(candidate)
        combined_contam = decontam.check(system + "\n" + prompt + "\n" + candidate)
        if candidate_contam["rejected"] or combined_contam["rejected"]:
            if candidate_contam["rejected"]:
                decontam_rejects["candidate_" + candidate_contam["reason"]] += 1
            if combined_contam["rejected"]:
                decontam_rejects["combined_" + combined_contam["reason"]] += 1
            continue
        policy_reason = response_policy_reason(candidate, detector)
        if policy_reason:
            policy_rejects[policy_reason] += 1
            continue
        if student_token_count(tokenizer, candidate) > MAX_NEW_TOKENS:
            continue
        exact_one, scores = _is_exact_one_failure(prompt, candidate, constraints)
        if exact_one and length_delta(tokenizer, chosen, candidate) <= 0.15:
            failed_type = next(c["type"] for c, passed in zip(constraints, scores) if not passed)
            return candidate, method, failed_type
    return None


def verify(requests: list[dict], responses: list[dict], ifeval_records: list[dict], tokenizer, tokenizer_sha256: str = "synthetic-test-tokenizer", detector=None) -> dict:
    decontam = Decontaminator(ifeval_records)
    by_id = {item["id"]: item for item in responses}
    sft_rows, dpo_rows = [], []
    counts: Counter = Counter()
    post_reject_reasons: Counter = Counter()
    policy_reject_reasons: Counter = Counter()
    near_miss_decontam_rejects: Counter = Counter()
    near_miss_policy_rejects: Counter = Counter()
    for request in requests:
        counts["requests"] += 1
        record = by_id.get(request["id"])
        if record is None:
            counts["missing_teacher_response"] += 1
            continue
        system = request["system"]
        prompt = request["user"]
        response = str(record.get("response", ""))
        constraints = request["constraints"]
        system_contam = decontam.check(system)
        prompt_contam = decontam.check(prompt)
        response_contam = decontam.check(response)
        combined_contam = decontam.check(system + "\n" + prompt + "\n" + response)
        if system_contam["rejected"] or prompt_contam["rejected"] or response_contam["rejected"] or combined_contam["rejected"]:
            counts["post_generation_decontam_rejected"] += 1
            if system_contam["rejected"]:
                post_reject_reasons["system_" + system_contam["reason"]] += 1
            if prompt_contam["rejected"]:
                post_reject_reasons["prompt_" + prompt_contam["reason"]] += 1
            if response_contam["rejected"]:
                post_reject_reasons["response_" + response_contam["reason"]] += 1
            if combined_contam["rejected"]:
                post_reject_reasons["combined_" + combined_contam["reason"]] += 1
            continue
        policy_reason = response_policy_reason(response, detector)
        if policy_reason:
            counts["teacher_response_policy_rejected"] += 1
            policy_reject_reasons[policy_reason] += 1
            continue
        max_new_tokens = min(int(request.get("max_new_tokens", MAX_NEW_TOKENS)), MAX_NEW_TOKENS)
        if student_token_count(tokenizer, response) > max_new_tokens:
            counts["teacher_response_over_token_limit"] += 1
            continue
        scores = score_constraints(prompt, response, constraints)
        counts["teacher_responses_checked"] += 1
        if not all(scores):
            counts["teacher_response_constraint_fail"] += 1
            continue
        counts["teacher_passes"] += 1
        sft_rows.append({
            "id": request["id"],
            "messages": [
                {"role": "system", "content": request["system"]},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            "constraint_results": scores,
            "constraints": constraints,
        })
        alternatives = record.get("alternatives", [])
        if not isinstance(alternatives, list):
            alternatives = []
        rejected = _select_rejected(system, prompt, response, constraints, [str(x) for x in alternatives], decontam, tokenizer, detector, near_miss_decontam_rejects, near_miss_policy_rejects)
        if rejected:
            rejected_response, method, failed_type = rejected
            _, rejected_scores = _is_exact_one_failure(prompt, rejected_response, constraints)
            dpo_rows.append({
                "id": request["id"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "prompt": prompt,
                "constraints": constraints,
                "chosen": response,
                "rejected": rejected_response,
                "chosen_scores": scores,
                "rejected_scores": rejected_scores,
                "violated_constraint": failed_type,
                "length_basis": "pinned Tensor64 student tokenizer tokens; relative delta <= 0.15",
                "length_delta": round(length_delta(tokenizer, response, rejected_response), 6),
                "rejected_source": method,
            })
            counts["dpo_pairs"] += 1
        else:
            counts["no_eligible_near_miss"] += 1

    return {
        "sft_rows": sft_rows,
        "dpo_rows": dpo_rows,
        "report": {
            "schema_version": "if-constraints-v1-verification-report",
            "counts": dict(sorted(counts.items())),
            "post_generation_decontam_rejects": dict(sorted(post_reject_reasons.items())),
            "response_policy_rejects": dict(sorted(policy_reject_reasons.items())),
            "near_miss_decontam_rejects": dict(sorted(near_miss_decontam_rejects.items())),
            "near_miss_policy_rejects": dict(sorted(near_miss_policy_rejects.items())),
            "response_policy": {
                "english_detector": "Lingua 2.2.0; 53 languages; first-ranked English required for responses with at least 45 alphabetic characters",
                "short_response_rules": "reject non-ASCII letters and listed foreign phrases; short ASCII responses are not language-classified",
                "reject_code_math_and_refusal_safety_boilerplate": True,
                "uncertainty_phrase_allowed": "I'm not sure.",
            },
            "decontamination": {
                "normalized_exact_match": True,
                "reject_any_shared_8gram": True,
                "checked_fields": ["system", "user prompt", "teacher response", "system + user + teacher response", "near-miss response", "system + user + near-miss response"],
                "ifeval_sha256": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
            },
            "student_tokenizer_sha256": tokenizer_sha256,
            "maximum_new_tokens": MAX_NEW_TOKENS,
            "dpo_requirements": "each rejected response fails exactly one checker and pinned student-token length differs by at most 15%",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, default=DEFAULT_OUT / "teacher_requests.jsonl")
    parser.add_argument("--responses", type=Path, required=True, help="JSONL with id, response, and optional alternatives array.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT / "verified")
    parser.add_argument("--ifeval-input", type=Path, help="Read a hash-pinned official input file without copying it.")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_STUDENT_TOKENIZER, help="Pinned Tensor64 student tokenizer.json")
    args = parser.parse_args()
    ifeval_records, _ = load_ifeval(args.ifeval_input)
    tokenizer, tokenizer_sha256 = load_student_tokenizer(args.tokenizer)
    detector = make_english_detector()
    result = verify(read_jsonl(args.requests), read_jsonl(args.responses), ifeval_records, tokenizer, tokenizer_sha256, detector)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft.jsonl", result["sft_rows"]), ("dpo_pairs.jsonl", result["dpo_rows"])):
        with (args.out_dir / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_path = args.out_dir / "verification_report.json"
    report_path.write_text(json.dumps(result["report"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(args.out_dir), "counts": result["report"]["counts"], "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
