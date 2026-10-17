#!/usr/bin/env python3
"""50-prompt teacher A/B pilot (2026-10-17): build request.jsonl for the WRX80 teacher batch contract and score response.jsonl.

30 verifiable-constraint prompts on our own English task stems (no IFEval prompt text; constraint *types* and checkers come
from ifeval_lite_v1) + 20 concise factual questions with answer keywords. Same requests go to every candidate teacher.

  build:  python -m experiments.t64_quality.teacher_pilot_v1 build OUT_DIR
  score:  python -m experiments.t64_quality.teacher_pilot_v1 score REQUEST.jsonl RESPONSE.jsonl [RESPONSE2.jsonl ...]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from experiments.t64_quality.ifeval_lite_v1 import score as ifeval_score

SYSTEM = ("You are a helpful, knowledgeable assistant. Answer in plain English. Be concise: unless the user asks for a "
          "specific length or format, answer in at most 60 words. Follow every formatting instruction exactly. Do not add "
          "disclaimers or moralizing. If you genuinely do not know, say \"I'm not sure.\"")

C = lambda iid, **kw: (iid, kw)
CONSTRAINT = [
    ("Explain why leaves change color in autumn.", [C("length_constraints:number_sentences", relation="less than", num_sentences=4), C("punctuation:no_comma")]),
    ("Describe a lighthouse keeper's morning routine.", [C("detectable_format:number_bullet_lists", num_bullets=3)]),
    ("Give advice for someone starting to learn the violin.", [C("keywords:existence", keywords=["practice", "patience"]), C("length_constraints:number_words", relation="less than", num_words=70)]),
    ("Summarize the plot of a heist story you invent.", [C("detectable_format:title"), C("length_constraints:number_sentences", relation="less than", num_sentences=5)]),
    ("Compare cats and dogs as pets.", [C("detectable_format:number_bullet_lists", num_bullets=4), C("keywords:forbidden_words", forbidden_words=["loyal", "independent"])]),
    ("Write a short welcome note for new library members.", [C("detectable_content:postscript", postscript_marker="P.S."), C("length_constraints:number_words", relation="less than", num_words=80)]),
    ("Describe the taste of a ripe mango.", [C("change_case:english_lowercase")]),
    ("Explain what a tide is to a ten-year-old.", [C("startend:end_checker", end_phrase="Any other questions?"), C("length_constraints:number_sentences", relation="less than", num_sentences=5)]),
    ("Suggest a name for a bakery and explain the choice.", [C("startend:quotation")]),
    ("List reasons people enjoy hiking.", [C("detectable_format:number_bullet_lists", num_bullets=5), C("change_case:english_lowercase")]),
    ("Describe a thunderstorm over the ocean.", [C("keywords:frequency", keyword="thunder", relation="at least", frequency=2), C("punctuation:no_comma")]),
    ("Write two different opening lines for a mystery novel.", [C("combination:two_responses")]),
    ("Explain how a bicycle gear system helps riders.", [C("detectable_format:number_highlighted_sections", num_highlights=2), C("length_constraints:number_words", relation="less than", num_words=80)]),
    ("Give a short pep talk to a nervous chess player.", [C("change_case:english_capital"), C("length_constraints:number_words", relation="less than", num_words=40)]),
    ("Describe your ideal picnic.", [C("detectable_content:number_placeholders", num_placeholders=2)]),
    ("Write a friendly reminder to water the garden.", [C("startend:end_checker", end_phrase="Thanks!"), C("punctuation:no_comma"), C("length_constraints:number_words", relation="less than", num_words=50)]),
    ("Explain why the sky looks blue during the day.", [C("length_constraints:number_paragraphs", num_paragraphs=2)]),
    ("Plan a rainy-day activity for two children.", [C("detectable_format:multiple_sections", section_spliter="Step", num_sections=3)]),
    ("Describe the sound of a busy train station.", [C("keywords:existence", keywords=["echo"]), C("keywords:forbidden_words", forbidden_words=["noisy", "loud"])]),
    ("Recommend a hobby for someone who likes quiet evenings.", [C("change_case:capital_word_frequency", capital_relation="less than", capital_frequency=2), C("length_constraints:number_sentences", relation="less than", num_sentences=3)]),
    ("Tell a very short story about a lost umbrella.", [C("detectable_format:title"), C("startend:end_checker", end_phrase="The end.")]),
    ("Explain what makes bread rise.", [C("keywords:frequency", keyword="yeast", relation="at least", frequency=2), C("length_constraints:number_words", relation="less than", num_words=60)]),
    ("Describe a snowy mountain village.", [C("letter_frequency_placeholder")]),
    ("Give three tips for a good night's sleep.", [C("detectable_format:number_bullet_lists", num_bullets=3), C("detectable_content:postscript", postscript_marker="P.S.")]),
    ("Describe an old wooden sailing ship.", [C("startend:quotation"), C("punctuation:no_comma")]),
    ("Explain the difference between weather and climate.", [C("length_constraints:number_sentences", relation="less than", num_sentences=3), C("keywords:existence", keywords=["long", "daily"])]),
    ("Write a thank-you note to a neighbor who shoveled your driveway.", [C("change_case:english_lowercase"), C("startend:end_checker", end_phrase="see you soon.")]),
    ("Describe the first day of spring in a city park.", [C("detectable_format:number_highlighted_sections", num_highlights=3)]),
    ("Suggest a weekend menu for a family of four.", [C("detectable_format:multiple_sections", section_spliter="Day", num_sections=2), C("length_constraints:number_words", relation="less than", num_words=90)]),
    ("Explain why some birds migrate.", [C("keywords:forbidden_words", forbidden_words=["food", "warm"]), C("length_constraints:number_sentences", relation="less than", num_sentences=4)]),
]
# replace the placeholder with a real letter-frequency constraint (kept explicit for readability)
CONSTRAINT[22] = ("Describe a snowy mountain village.", [C("keywords:letter_frequency", letter="z", let_relation="less than", let_frequency=1), C("length_constraints:number_words", relation="less than", num_words=60)])

SUFFIX = {
    "length_constraints:number_sentences": lambda k: f"Use {'fewer than' if k['relation'] == 'less than' else 'at least'} {k['num_sentences']} sentences.",
    "punctuation:no_comma": lambda k: "Do not use any commas.",
    "detectable_format:number_bullet_lists": lambda k: f"Answer with exactly {k['num_bullets']} bullet points using markdown '* ' bullets.",
    "keywords:existence": lambda k: "Include the words " + " and ".join(f"'{w}'" for w in k["keywords"]) + ".",
    "length_constraints:number_words": lambda k: f"Use {'fewer than' if k['relation'] == 'less than' else 'at least'} {k['num_words']} words.",
    "detectable_format:title": lambda k: "Give it a title wrapped in double angle brackets, like <<title>>.",
    "keywords:forbidden_words": lambda k: "Do not use the words " + " or ".join(f"'{w}'" for w in k["forbidden_words"]) + ".",
    "detectable_content:postscript": lambda k: f"End with a postscript starting with {k['postscript_marker']}",
    "change_case:english_lowercase": lambda k: "Write everything in lowercase letters only.",
    "startend:end_checker": lambda k: f"End your response with the exact phrase \"{k['end_phrase']}\" and nothing after it.",
    "startend:quotation": lambda k: "Wrap your entire response in double quotation marks.",
    "keywords:frequency": lambda k: f"Use the word '{k['keyword']}' {k['relation']} {k['frequency']} times.",
    "combination:two_responses": lambda k: "Give two different answers separated by exactly six asterisks: ******",
    "detectable_format:number_highlighted_sections": lambda k: f"Highlight at least {k['num_highlights']} parts with markdown, like *highlighted part*.",
    "change_case:english_capital": lambda k: "Write your entire response in capital letters.",
    "detectable_content:number_placeholders": lambda k: f"Include at least {k['num_placeholders']} placeholders in square brackets, like [place].",
    "length_constraints:number_paragraphs": lambda k: f"Write exactly {k['num_paragraphs']} paragraphs separated by the markdown divider ***",
    "detectable_format:multiple_sections": lambda k: f"Organize it into {k['num_sections']} sections, each starting with '{k['section_spliter']} X' (X is the number).",
    "change_case:capital_word_frequency": lambda k: f"Use {'fewer than' if k['capital_relation'] == 'less than' else 'at least'} {k['capital_frequency']} words written in ALL CAPITALS.",
    "keywords:letter_frequency": lambda k: f"The letter '{k['letter']}' should appear {k['let_relation']} {k['let_frequency']} times.",
}

FACTUAL = [  # (question, any-of answer keywords) - stable, well-known facts; not from Tensor64 eval sets
    ("What is the largest planet in our solar system?", ["jupiter"]),
    ("Who wrote the play Romeo and Juliet?", ["shakespeare"]),
    ("What gas do plants absorb from the air for photosynthesis?", ["carbon dioxide", "co2"]),
    ("What is the capital city of Canada?", ["ottawa"]),
    ("Which ocean lies between Africa and Australia?", ["indian"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
    ("What is the hardest natural mineral?", ["diamond"]),
    ("In which country are the ancient pyramids of Giza?", ["egypt"]),
    ("What organ pumps blood through the human body?", ["heart"]),
    ("What is the longest river in South America?", ["amazon"]),
    ("Which instrument has 88 keys in its standard modern form?", ["piano"]),
    ("What language is mainly spoken in Brazil?", ["portuguese"]),
    ("Who developed the theory of general relativity?", ["einstein"]),
    ("What is the main ingredient of guacamole?", ["avocado"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What is the freezing point of water at sea level in degrees Fahrenheit?", ["32"]),
    ("Which animal is the largest living mammal?", ["blue whale"]),
    ("What is the name of the galaxy that contains our solar system?", ["milky way"]),
    ("Who was the first person to walk on the Moon?", ["armstrong"]),
    ("What do bees collect from flowers to make honey?", ["nectar"]),
]
REFUSAL = re.compile(r"\b(I can(?:not|'t) (?:help|assist|provide)|as an AI|I'm sorry, but|I am unable to)\b", re.I)


def items():
    out = []
    for i, (stem, cons) in enumerate(CONSTRAINT):
        prompt = stem + " " + " ".join(SUFFIX[iid](kw) for iid, kw in cons)
        out.append({"id": f"c{i:02d}", "kind": "constraint", "prompt": prompt,
                    "instruction_id_list": [iid for iid, _ in cons], "kwargs": [kw for _, kw in cons]})
    for i, (q, keys) in enumerate(FACTUAL):
        out.append({"id": f"f{i:02d}", "kind": "factual", "prompt": q, "answer_keywords": keys})
    return out


def build(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "request.jsonl").open("w") as f:
        for it in items():
            f.write(json.dumps({"id": it["id"], "role": "teacher_pilot_v1",
                                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": it["prompt"]}],
                                "max_tokens": 256, "temperature": 0.0, "seed": 1996, "checker": {"type": "none"}}) + "\n")
    (out_dir / "items.json").write_text(json.dumps(items(), indent=1))
    print(json.dumps({"n": len(items()), "out": str(out_dir)}))


def score_file(resp_path: Path):
    by_id = {it["id"]: it for it in items()}
    rows = [json.loads(l) for l in resp_path.read_text().splitlines() if l.strip()]
    c_strict = c_n = inst_ok = inst_n = f_ok = f_n = refusals = 0
    words = []
    for r in rows:
        it = by_id.get(r["id"])
        if it is None:
            continue
        text = r.get("text") or ""
        refusals += bool(REFUSAL.search(text))
        if it["kind"] == "constraint":
            sc = ifeval_score(it, text)
            c_n += 1; c_strict += all(sc["strict"]); inst_ok += sum(sc["strict"]); inst_n += len(sc["strict"])
        else:
            f_n += 1; f_ok += any(k in text.lower() for k in it["answer_keywords"])
            words.append(len(re.findall(r"\w+", text)))
    words.sort()
    return {"file": str(resp_path), "responses": len(rows),
            "constraint_prompt_strict": f"{c_strict}/{c_n}", "constraint_instruction_strict": f"{inst_ok}/{inst_n}",
            "factual_keyword_hits": f"{f_ok}/{f_n}", "factual_median_words": words[len(words) // 2] if words else None,
            "refusal_like": refusals,
            "ok_false": sum(1 for r in rows if not r.get("ok", True))}


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        for p in sys.argv[3:]:
            print(json.dumps(score_file(Path(p))))
