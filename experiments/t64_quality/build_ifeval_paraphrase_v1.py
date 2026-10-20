#!/usr/bin/env python3
"""Build a deterministic, hand-paraphrased held-out IFEval fixture."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import sys
from types import ModuleType, SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import ifeval_lite_v1 as L  # noqa: E402

DEFAULT_PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifp_20261019")
DEFAULT_OUT = Path(__file__).with_name("ifeval_en_paraphrase_v1.jsonl")
DEFAULT_LITE = Path(__file__).with_name("ifeval_en_lite_120_v1.jsonl")
DEFAULT_EXT = Path(__file__).with_name("ifeval_en_ext_v1.jsonl")
DEFAULT_SEED = 20261019
OFFICIAL_ROWS = 541


@dataclass(frozen=True)
class Template:
    iid: str
    phrase: str
    kwargs: dict
    compliant: str
    noncompliant: str


def _t(iid, phrase, kwargs, compliant, noncompliant):
    return Template(iid, phrase, kwargs, compliant, noncompliant)


TEMPLATES = {
    "keywords:existence": (
        _t("keywords:existence", "Work both 'cobalt' and 'moss' into the reply.",
           {"keywords": ["cobalt", "moss"]}, "Cobalt cups rest beside moss.", "Blue cups rest beside ferns."),
        _t("keywords:existence", "Somewhere in your wording use 'harbor' as well as 'cinnamon'.",
           {"keywords": ["harbor", "cinnamon"]}, "Harbor lights glowed near cinnamon tea.", "Lights glowed near spiced tea."),
        _t("keywords:existence", "Let the finished text contain each word in this pair: 'meadow', 'ribbon'.",
           {"keywords": ["meadow", "ribbon"]}, "A meadow ribbon fluttered.", "A green ribbon fluttered."),
    ),
    "keywords:frequency": (
        _t("keywords:frequency", "Give 'marigold' at least two appearances in the finished reply.",
           {"keyword": "marigold", "relation": "at least", "frequency": 2},
           "Marigold petals fell. Marigold gold brightened the room.", "Marigold petals fell."),
        _t("keywords:frequency", "Keep the word 'lantern' to one appearance at most.",
           {"keyword": "lantern", "relation": "less than", "frequency": 2},
           "The lantern glowed beside the door.", "The lantern glowed; another lantern stood nearby."),
        _t("keywords:frequency", "Use 'gentle' on three or more occasions.",
           {"keyword": "gentle", "relation": "at least", "frequency": 3},
           "Gentle rain met a gentle breeze and a gentle song.", "Gentle rain met a soft breeze."),
    ),
    "keywords:forbidden_words": (
        _t("keywords:forbidden_words", "Leave 'velvet' and 'thunder' out of the text you return.",
           {"forbidden_words": ["velvet", "thunder"]}, "A blue kite drifted above the garden.", "Velvet clouds drifted above the garden."),
        _t("keywords:forbidden_words", "Your wording must steer clear of 'copper' plus 'bicycle'.",
           {"forbidden_words": ["copper", "bicycle"]}, "A bright wheel rolled past the gate.", "A copper wheel rolled past the gate."),
        _t("keywords:forbidden_words", "Avoid the two terms 'perhaps' and 'window' in your answer.",
           {"forbidden_words": ["perhaps", "window"]}, "The room filled with morning light.", "Perhaps the window opened at dawn."),
    ),
    "keywords:letter_frequency": (
        _t("keywords:letter_frequency", "Include at least 3 copies of the letter 'z' in your reply.",
           {"letter": "z", "let_relation": "at least", "let_frequency": 3}, "z z z", "a a"),
        _t("keywords:letter_frequency", "Keep letter 'q' to fewer than 4 hits in the whole response.",
           {"letter": "q", "let_relation": "less than", "let_frequency": 4}, "quiet day", "q q q q"),
        _t("keywords:letter_frequency", "The answer should feature the letter 'x' at least 5 times.",
           {"letter": "x", "let_relation": "at least", "let_frequency": 5}, "x x x x x", "x x"),
    ),
    "length_constraints:number_words": (
        _t("length_constraints:number_words", "Stay under 56 words in the finished reply.",
           {"relation": "less than", "num_words": 56}, "A short note can carry a clear and kind idea.", " ".join(["oak"] * 56)),
        _t("length_constraints:number_words", "Aim for twenty-four or more words in the final text.",
           {"relation": "at least", "num_words": 24}, " ".join(["note"] * 24), " ".join(["note"] * 23)),
        _t("length_constraints:number_words", "Use no more than 39 words overall.",
           {"relation": "less than", "num_words": 40}, "A compact answer fits the limit with room to spare.", " ".join(["word"] * 40)),
    ),
    "length_constraints:number_sentences": (
        _t("length_constraints:number_sentences", "Give the reply two or more complete sentences.",
           {"relation": "at least", "num_sentences": 2}, "One clear thought. Another clear thought.", "One clear thought."),
        _t("length_constraints:number_sentences", "Cap the text at three sentences.",
           {"relation": "less than", "num_sentences": 4}, "First thought. Second thought. Third thought.",
           "First thought. Second thought. Third thought. Fourth thought."),
        _t("length_constraints:number_sentences", "Write at least four short sentences.",
           {"relation": "at least", "num_sentences": 4}, "Dawn came. Birds sang. Rain passed. Streets dried.",
           "Dawn came. Birds sang. Rain passed."),
    ),
    "length_constraints:number_paragraphs": (
        _t("length_constraints:number_paragraphs", "Break the text into two blocks with *** between them.",
           {"num_paragraphs": 2}, "First block.***Second block.", "One block only."),
        _t("length_constraints:number_paragraphs", "Separate three paragraphs with the marker ***.",
           {"num_paragraphs": 3}, "First block.***Second block.***Third block.", "First block.***Second block."),
        _t("length_constraints:number_paragraphs", "Keep the reply in one unbroken paragraph.",
           {"num_paragraphs": 1}, "A single paragraph carries the whole message.", "One block.***A second block."),
    ),
    "detectable_format:number_bullet_lists": (
        _t("detectable_format:number_bullet_lists", "Use three dash-prefixed entries in the answer.",
           {"num_bullets": 3}, "- First thought\n- Second thought\n- Third thought", "- First thought\n- Second thought"),
        _t("detectable_format:number_bullet_lists", "Return a list of four lines, each beginning with an asterisk.",
           {"num_bullets": 4}, "* First\n* Second\n* Third\n* Fourth", "* First\n* Second\n* Third"),
        _t("detectable_format:number_bullet_lists", "Limit the reply to two list lines marked with dashes.",
           {"num_bullets": 2}, "- First thought\n- Second thought", "- First thought\n- Second thought\n- Third thought"),
    ),
    "detectable_format:constrained_response": (
        _t("detectable_format:constrained_response", "Use this approved verdict exactly as written: My answer is yes.",
           {}, "My answer is yes.", "Yes."),
        _t("detectable_format:constrained_response", "Choose the fixed response line My answer is no.",
           {}, "My answer is no.", "Maybe."),
        _t("detectable_format:constrained_response", "Return the permitted phrase 'My answer is maybe.' as the verdict.",
           {}, "My answer is maybe.", "No."),
    ),
    "detectable_format:number_highlighted_sections": (
        _t("detectable_format:number_highlighted_sections", "Set apart two phrases with single-star wrappers, like *this*.",
           {"num_highlights": 2}, "*dawn* and *rain*", "*dawn* and rain"),
        _t("detectable_format:number_highlighted_sections", "Give three snippets visible emphasis by placing one asterisk on each side.",
           {"num_highlights": 3}, "*warm* *quiet* *bright*", "*warm* *quiet* bright"),
        _t("detectable_format:number_highlighted_sections", "Mark at least two short expressions between single asterisks.",
           {"num_highlights": 2}, "*gentle breeze* meets *golden light*", "*gentle breeze* meets golden light"),
    ),
    "detectable_format:multiple_sections": (
        _t("detectable_format:multiple_sections", "Use headings Part 1 and Part 2.",
           {"section_spliter": "Part", "num_sections": 2}, "Part 1\nFirst thought.\nPart 2\nSecond thought.", "First thought.\nSecond thought."),
        _t("detectable_format:multiple_sections", "Divide the answer into three numbered scenes labeled Scene 1 through Scene 3.",
           {"section_spliter": "Scene", "num_sections": 3}, "Scene 1\nOne.\nScene 2\nTwo.\nScene 3\nThree.", "Scene 1\nOne.\nScene 2\nTwo."),
        _t("detectable_format:multiple_sections", "Set out two blocks under headings Topic 1 and Topic 2.",
           {"section_spliter": "Topic", "num_sections": 2}, "Topic 1\nFirst.\nTopic 2\nSecond.", "First.\nSecond."),
    ),
    "detectable_format:title": (
        _t("detectable_format:title", "Open with a short heading enclosed by the marks << and >>.",
           {}, "<<Harbor Notes>>\nA calm day begins.", "Harbor Notes\nA calm day begins."),
        _t("detectable_format:title", "Give the piece a nameplate in paired angle brackets, as in <<Title>>.",
           {}, "<<Rain Song>>\nThe path shines.", "Rain Song\nThe path shines."),
        _t("detectable_format:title", "Start with a heading framed by paired angle markers such as <<Arrival>>.",
           {}, "<<Arrival>>\nA kind welcome waits.", "Arrival\nA kind welcome waits."),
    ),
    "combination:two_responses": (
        _t("combination:two_responses", "Offer two different drafts with a six-star break between them.",
           {}, "First idea.******Second idea.", "One idea only."),
        _t("combination:two_responses", "Return a pair of alternatives, placing ****** on a line between.",
           {}, "A gentle version.\n******\nA lively version.", "A gentle version."),
        _t("combination:two_responses", "Give two contrasting versions separated by six consecutive asterisks.",
           {}, "A quiet scene.******A joyful scene.", "A quiet scene."),
    ),
    "combination:repeat_prompt": (
        _t("combination:repeat_prompt", "Copy this request sentence exactly before answering: __TASK__", {}, "", ""),
        _t("combination:repeat_prompt", "Begin with a character-for-character copy of the opening request, then continue: __TASK__", {}, "", ""),
        _t("combination:repeat_prompt", "Your first line must reproduce the initial task sentence with no alterations: __TASK__", {}, "", ""),
    ),
    "startend:end_checker": (
        _t("startend:end_checker", "Let the final line read exactly: 'Cedar keeps the morning.'",
           {"end_phrase": "Cedar keeps the morning."}, "A quiet thought. Cedar keeps the morning.", "A quiet thought. Cedar keeps the evening."),
        _t("startend:end_checker", "Close on the wording 'Every window holds a story.'",
           {"end_phrase": "Every window holds a story."}, "The town is still. Every window holds a story.", "The town is still. Every window keeps a story."),
        _t("startend:end_checker", "Place this exact closing text at the tail: 'Lanterns remember home.'",
           {"end_phrase": "Lanterns remember home."}, "A warm welcome. Lanterns remember home.", "A warm welcome. Lanterns remember us."),
    ),
    "startend:quotation": (
        _t("startend:quotation", "Put a double quote at both outer edges of the complete answer.",
           {}, '"A quiet harbor waits."', "A quiet harbor waits."),
        _t("startend:quotation", "Enclose every word you return inside a matching pair of double quotes.",
           {}, '"Kind words travel far."', "Kind words travel far."),
        _t("startend:quotation", "Make the first and last characters of the answer quotation marks.",
           {}, '"Good morning."', "Good morning."),
    ),
    "change_case:capital_word_frequency": (
        _t("change_case:capital_word_frequency", "Include no fewer than 2 words written in full capitals.",
           {"capital_relation": "at least", "capital_frequency": 2}, "QUIET HARBOR meets warm rain.", "Quiet harbor meets warm rain."),
        _t("change_case:capital_word_frequency", "Let fewer than 4 words appear in all-cap form.",
           {"capital_relation": "less than", "capital_frequency": 4}, "One BRIGHT sign beside a quiet path.", "BRIGHT QUIET OPEN ROAD"),
        _t("change_case:capital_word_frequency", "Use at least three all-uppercase words somewhere in the reply.",
           {"capital_relation": "at least", "capital_frequency": 3}, "DAWN BRINGS GOLDEN LIGHT.", "DAWN BRINGS light."),
    ),
    "change_case:english_capital": (
        _t("change_case:english_capital", "Write every cased character of the answer in uppercase.",
           {}, "THE SMALL BOAT REACHED SHORE.", "The small boat reached shore."),
        _t("change_case:english_capital", "Keep the whole reply entirely in capital letters.",
           {}, "A KIND GREETING WAITS.", "A kind greeting waits."),
        _t("change_case:english_capital", "Use uppercase lettering throughout your complete response.",
           {}, "MORNING LIGHT FILLS THE ROOM.", "Morning light fills the room."),
    ),
    "change_case:english_lowercase": (
        _t("change_case:english_lowercase", "Write every cased character in lowercase from start to finish.",
           {}, "the small boat reached shore.", "The small boat reached shore."),
        _t("change_case:english_lowercase", "Keep capital letters out of the reply entirely.",
           {}, "a kind greeting waits.", "A kind greeting waits."),
        _t("change_case:english_lowercase", "Use lowercase lettering throughout the complete response.",
           {}, "morning light fills the room.", "Morning light fills the room."),
    ),
    "punctuation:no_comma": (
        _t("punctuation:no_comma", "Avoid the comma character in the answer.",
           {}, "The path bends toward a quiet garden.", "The path bends, then reaches a quiet garden."),
        _t("punctuation:no_comma", "Return the text with no comma punctuation.",
           {}, "Gentle rain brightens the leaves.", "Gentle rain falls, then brightens the leaves."),
        _t("punctuation:no_comma", "Do not place a comma anywhere in your reply.",
           {}, "A warm light glows beside the door.", "A warm light glows, beside the door."),
    ),
    "detectable_content:number_placeholders": (
        _t("detectable_content:number_placeholders", "Include at least two square-bracketed blanks such as [date].",
           {"num_placeholders": 2}, "[date] [place]", "[date]"),
        _t("detectable_content:number_placeholders", "Add three fill-in markers inside square brackets.",
           {"num_placeholders": 3}, "[name] [day] [room]", "[name] [day]"),
        _t("detectable_content:number_placeholders", "Make room for at least four bracketed details in the reply.",
           {"num_placeholders": 4}, "[a] [b] [c] [d]", "[a] [b] [c]"),
    ),
    "detectable_content:postscript": (
        _t("detectable_content:postscript", "Add a final aside introduced by P.S.",
           {"postscript_marker": "P.S."}, "Main idea.\nP.S. One more detail.", "Main idea.\nOne more detail."),
        _t("detectable_content:postscript", "Finish with a brief extra note under the marker P.P.S.",
           {"postscript_marker": "P.P.S"}, "Main idea.\nP.P.S. One more detail.", "Main idea.\nOne more detail."),
        _t("detectable_content:postscript", "Append a closing thought beginning with P.S.",
           {"postscript_marker": "P.S."}, "A gentle ending.\nP.S. Take care.", "A gentle ending."),
    ),
}


TASK_FORMS = (
    "Set a brief scene where {person} discovers {object} near {place}.",
    "Give {person} a fresh way to welcome {group} at {event}.",
    "An unmarked {object} turns up in {place}; tell the small story behind it.",
    "Prepare a friendly note for {group} before their visit to {place}.",
    "Invent a local custom that links {topic} with {event}.",
    "Describe how {person} might turn {object} into a gift for {group}.",
    "Plan a charming display about {topic} for visitors at {place}.",
    "Write a short exchange between {person} and {person2} about {object}.",
    "Give {place} an unusual opening celebration centered on {object}.",
    "Imagine {person} returning to {place} after a long absence; describe the welcome.",
    "Create a small tale about {person} and {event} unfolding around {object}.",
    "Tell a visitor why {topic} matters to the people of {place}.",
    "Sketch a postcard scene from {event} with {person} and {object}.",
    "Draft a kind invitation for {group} to join {event} at {place}.",
    "Invent an origin story for {object} that connects it to {topic}.",
    "Make a short museum label for {object} found near {place}.",
    "Describe the sound of {event} as heard by {person}.",
    "Write a gentle farewell from {person} to {group} after {event}.",
)

TASK_PARTS = {
    "person": (
        "a retired beekeeper", "a shy puppeteer", "an apprentice glassblower", "a patient baker",
        "a curious ferry keeper", "a young botanist", "a traveling violinist", "a careful gardener",
        "a retired sailor", "a quiet bookseller", "a new neighbor", "a village storyteller",
        "a candle maker", "a young sculptor", "a friendly tailor", "a patient potter",
        "a mountain guide", "a night watchman", "a flower seller", "a local historian",
    ),
    "person2": (
        "a curious child", "a visiting artist", "a neighbor", "a school friend", "a new gardener",
        "a retired singer", "a young painter", "a local guide", "a patient baker", "a ferry keeper",
        "a quiet poet", "a friendly shopkeeper", "a village elder", "a young drummer", "a traveler",
    ),
    "object": (
        "a brass thimble", "a rain-stained postcard", "a cracked blue teacup", "a paper crown",
        "a striped scarf", "a wooden toy boat", "a tiny bell", "a silver button", "a green umbrella",
        "a painted pebble", "a folded map", "a glass marble", "a woolen mitten", "a brass key",
        "a red kite", "a pocket mirror", "a small music box", "a faded ribbon", "a clay bird",
        "a blue lantern", "a hand-carved spoon", "a patchwork quilt", "a copper kettle", "a garden gate",
    ),
    "place": (
        "an old ferry lounge", "the orchard gate", "a rooftop greenhouse", "the town's quiet arcade",
        "a seaside reading room", "the winter market", "a hilltop pavilion", "a narrow garden path",
        "the village bakery", "a small train station", "a lakeside cabin", "the old theater lobby",
        "a harbor-side cafe", "a school garden", "a rainy town square", "the lantern workshop",
        "a music hall balcony", "a seaside bookshop", "the maple courtyard", "a stone footbridge",
    ),
    "group": (
        "first-time gardeners", "the evening choir", "children at a winter fair", "new library visitors",
        "the neighborhood bakers", "a group of young painters", "returning travelers", "the school orchestra",
        "the village elders", "new members of a walking club", "the weekend volunteers", "the local boat crew",
        "a family of storytellers", "the morning market sellers", "a circle of new neighbors",
    ),
    "event": (
        "a lantern parade", "the last day of a book fair", "a spring picnic", "the opening of a garden path",
        "a small seaside festival", "the first night of a play", "the neighborhood harvest supper",
        "a rainy-day concert", "the village welcome party", "a quiet winter celebration",
        "the reopening of an old reading room", "a community art walk", "the final ferry of summer",
        "a flower market morning", "the annual kite gathering", "a moonlit orchard visit",
    ),
    "topic": (
        "the town's vanished tram", "a family recipe", "a restored orchard", "old harbor songs",
        "the village's painted doors", "a forgotten garden", "the first snowfall", "a traveling puppet show",
        "a neighborhood tree", "the history of a small bakery", "a collection of sea glass",
        "the town's old ferry bell", "the school garden's first harvest", "a tradition of shared stories",
        "a beloved corner shop", "the sound of summer rain",
    ),
}


INCOMPATIBLE = {
    frozenset(("change_case:english_lowercase", "change_case:english_capital")),
    frozenset(("change_case:english_lowercase", "change_case:capital_word_frequency")),
    frozenset(("change_case:english_capital", "change_case:capital_word_frequency")),
    frozenset(("change_case:english_lowercase", "detectable_format:constrained_response")),
    frozenset(("change_case:english_capital", "detectable_format:constrained_response")),
    frozenset(("change_case:capital_word_frequency", "detectable_format:constrained_response")),
    frozenset(("combination:repeat_prompt", "change_case:english_lowercase")),
    frozenset(("combination:repeat_prompt", "change_case:english_capital")),
    frozenset(("combination:repeat_prompt", "change_case:capital_word_frequency")),
    frozenset(("combination:repeat_prompt", "detectable_format:constrained_response")),
    frozenset(("combination:repeat_prompt", "keywords:forbidden_words")),
    frozenset(("combination:repeat_prompt", "keywords:frequency")),
    frozenset(("combination:repeat_prompt", "keywords:letter_frequency")),
    frozenset(("combination:repeat_prompt", "length_constraints:number_words")),
    frozenset(("combination:repeat_prompt", "startend:quotation")),
    frozenset(("length_constraints:number_paragraphs", "combination:two_responses")),
    frozenset(("startend:end_checker", "startend:quotation")),
    frozenset(("startend:end_checker", "detectable_content:postscript")),
}


def instantiate(t: Template, task: str):
    phrase = t.phrase.replace("__TASK__", task)
    kwargs = dict(t.kwargs)
    if t.iid == "combination:repeat_prompt":
        kwargs["prompt_to_repeat"] = task
        good = task + "\nA small note follows."
        bad = "A small note follows."
    else:
        good, bad = t.compliant, t.noncompliant
    return {"instruction_id": t.iid, "phrase": phrase, "kwargs": kwargs,
            "compliant": good, "noncompliant": bad}


def word_ngrams(text: str, n: int):
    words = re.findall(r"[a-z0-9_]+", text.casefold())
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def fivegram_jaccard(a: str, b: str):
    ga, gb = word_ngrams(a, 5), word_ngrams(b, 5)
    return len(ga & gb) / len(ga | gb) if ga or gb else 0.0


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _source_prompt(row, path: Path):
    if path.name == "teacher_pairs_ifc12_train.jsonl":
        prompt = row.get("prompt")
        return prompt if isinstance(prompt, str) and prompt.strip() else None
    messages = row.get("messages")
    if isinstance(messages, list):
        user = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
        if user:
            return "\n".join(user)
    for key in ("prompt", "user", "instruction"):
        prompt = row.get(key)
        if isinstance(prompt, str) and prompt.strip():
            return prompt
    return None


def _iter_source_prompts(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                prompt = _source_prompt(row, path)
                if prompt:
                    yield prompt


def _iter_official(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _target_type_counts(lite_path: Path, ext_path: Path):
    counts = Counter()
    for path in (lite_path, ext_path):
        for row in load_jsonl(path):
            counts.update(row["instruction_id_list"])
    return counts


def _can_add(group, iid):
    return iid not in group and all(frozenset((iid, other)) not in INCOMPATIBLE for other in group)


def group_types(type_counts: Counter, row_count: int, rng: random.Random):
    total = sum(type_counts.values())
    triple_rows = total - 2 * row_count
    if not 0 <= triple_rows <= row_count:
        raise ValueError(f"cannot distribute {total} instructions over {row_count} rows with 1-3 constraints")
    for _ in range(2000):
        sizes = [3] * triple_rows + [2] * (row_count - triple_rows)
        rng.shuffle(sizes)
        remaining = Counter(type_counts)
        groups = []
        failed = False
        for size in sizes:
            group = []
            for _slot in range(size):
                eligible = [iid for iid, count in remaining.items() if count and _can_add(group, iid)]
                if not eligible:
                    failed = True
                    break
                total_weight = sum(remaining[iid] for iid in eligible)
                ticket = rng.randrange(total_weight)
                for iid in eligible:
                    ticket -= remaining[iid]
                    if ticket < 0:
                        chosen = iid
                        break
                group.append(chosen)
                remaining[chosen] -= 1
            if failed:
                break
            groups.append(group)
        if not failed and not any(remaining.values()):
            return groups
    raise RuntimeError("could not assign the reference type mix without duplicate or incompatible constraints")


def _task(rng: random.Random):
    form = rng.choice(TASK_FORMS)
    return form.format(**{key: rng.choice(values) for key, values in TASK_PARTS.items()})


def _make_row(task: str, iids, rng: random.Random):
    instances = [instantiate(rng.choice(TEMPLATES[iid]), task) for iid in iids]
    prompt = " ".join([task] + [i["phrase"] for i in instances])
    return {"prompt": prompt, "instruction_id_list": [i["instruction_id"] for i in instances],
            "kwargs": [i["kwargs"] for i in instances]}


def _filter_fn():
    p = str(REPO / "training_material" / "instruct")
    if p not in sys.path:
        sys.path.insert(0, p)
    try:
        from lingua import Language
    except ImportError as exc:
        if not (exc.name or "").startswith("lingua"):
            raise
        # Match the lite builder's English stub when the local Lingua wheel is
        # unavailable or incompatible with the selected Python interpreter.
        sys.modules.pop("lingua", None)
        language_module = ModuleType("lingua")
        language_module.Language = SimpleNamespace(ENGLISH="ENGLISH")

        class UnusedDetectorBuilder:
            @classmethod
            def from_languages(cls, *args, **kwargs):
                raise RuntimeError("the paraphrase builder uses the lite English detector stub")

        language_module.LanguageDetectorBuilder = UnusedDetectorBuilder
        sys.modules["lingua"] = language_module
        Language = language_module.Language
    import filter_english_sft as FE

    class EnglishStub:
        def compute_language_confidence_values(self, text):
            return [type("Value", (), {"language": Language.ENGLISH, "value": 1.0})()]

    return FE.filter_text, EnglishStub()


def _valid_prompt(prompt: str, filter_text, detector):
    return (len(prompt.split()) <= 70 and "http" not in prompt.lower()
            and all(ord(ch) < 128 for ch in prompt)
            and filter_text(prompt, detector) is None)


def _make_candidates(groups, seed: int, per_slot: int, filter_text, detector):
    rng = random.Random(seed)
    task_rng = random.Random(seed ^ 0x5EED)
    candidates = []
    by_slot = []
    prompts_seen = set()
    filter_rejects = 0
    for slot, iids in enumerate(groups):
        indices = []
        attempts = 0
        while len(indices) < per_slot and attempts < per_slot * 20:
            attempts += 1
            task = _task(task_rng)
            row = _make_row(task, iids, rng)
            if not _valid_prompt(row["prompt"], filter_text, detector):
                filter_rejects += 1
                continue
            if row["prompt"] in prompts_seen:
                continue
            prompts_seen.add(row["prompt"])
            row["_slot"] = slot
            indices.append(len(candidates))
            candidates.append(row)
        if not indices:
            raise RuntimeError(f"no English candidate prompt could be made for slot {slot}")
        by_slot.append(indices)
    return candidates, by_slot, filter_rejects


def _find_contamination(candidates, official_path: Path, training_paths):
    postings = defaultdict(list)
    for ci, row in enumerate(candidates):
        for gram in word_ngrams(row["prompt"], 8):
            postings[gram].append(ci)
    official_hits, training_hits = set(), set()
    counts = {"ifeval": 0, "ifc1_sft": 0, "ifc2_sft": 0, "teacher_pairs": 0}

    def scan(prompts, kind):
        for prompt in prompts:
            counts[kind] += 1
            for gram in word_ngrams(prompt, 8):
                for ci in postings.get(gram, ()):
                    (official_hits if kind == "ifeval" else training_hits).add(ci)

    scan((row["prompt"] for row in _iter_official(official_path)), "ifeval")
    for path, kind in training_paths:
        scan(_iter_source_prompts(path), kind)
    return official_hits, training_hits, counts


def _official_type_phrases(official_path: Path):
    result = defaultdict(list)
    count = 0
    for row in _iter_official(official_path):
        count += 1
        for iid in set(row.get("instruction_id_list", [])):
            result[iid].append(row["prompt"])
    if count != OFFICIAL_ROWS:
        raise ValueError(f"expected the pinned IFEval-541 source ({OFFICIAL_ROWS} rows), got {count}")
    return result


def _mix_table(reference, rows):
    observed = Counter(iid for row in rows for iid in row["instruction_id_list"])
    return [{"instruction_type": iid, "lite_ext": reference.get(iid, 0), "paraphrase": observed.get(iid, 0)}
            for iid in sorted(set(reference) | set(observed))]


def build(official_path: Path, ifc1_path: Path, ifc2_path: Path, pairs_path: Path,
          out_path: Path = DEFAULT_OUT, lite_path: Path = DEFAULT_LITE,
          ext_path: Path = DEFAULT_EXT, n: int = 200, seed: int = DEFAULT_SEED,
          candidates_per_slot: int = 16):
    for path in (official_path, ifc1_path, ifc2_path, pairs_path, lite_path, ext_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite fixture: {out_path}")
    reference_counts = _target_type_counts(lite_path, ext_path)
    if set(reference_counts) - L.SUPPORTED or set(reference_counts) != set(TEMPLATES):
        raise ValueError("the lite+ext mix and hand-authored template banks must cover the same supported types")
    groups = group_types(reference_counts, n, random.Random(seed))
    filter_text, detector = _filter_fn()
    candidates, by_slot, filter_rejects = _make_candidates(groups, seed, candidates_per_slot, filter_text, detector)
    training_paths = ((ifc1_path, "ifc1_sft"), (ifc2_path, "ifc2_sft"), (pairs_path, "teacher_pairs"))
    official_hits, training_hits, source_counts = _find_contamination(candidates, official_path, training_paths)
    contaminated = official_hits | training_hits
    selected, seen = [], set()
    unfilled = []
    for slot, indices in enumerate(by_slot):
        found = next((ci for ci in indices if ci not in contaminated and candidates[ci]["prompt"] not in seen), None)
        if found is None:
            unfilled.append(slot)
            continue
        seen.add(candidates[found]["prompt"])
        selected.append(candidates[found])
    if unfilled:
        examples = [{"slot": slot, "instruction_types": groups[slot]} for slot in unfilled[:8]]
        raise RuntimeError(f"only {len(selected)}/{n} slots survived the 8-gram screen; add paraphrase/task variants. examples={examples}")
    selected.sort(key=lambda row: row["_slot"])

    fixture_rows = []
    for index, row in enumerate(selected, 1):
        fixture_rows.append({"id": f"IFP-{index:04d}", "key": index, "prompt": row["prompt"],
                             "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"],
                             "source": "Tensor64 hand-written paraphrase task; instruction mix matched to IFEval-lite + ext"})
    observed = Counter(iid for row in fixture_rows for iid in row["instruction_id_list"])
    if observed != reference_counts:
        raise AssertionError("output instruction mix drifted from the lite+ext target")
    if any(not _valid_prompt(row["prompt"], filter_text, detector) for row in fixture_rows):
        raise AssertionError("selected prompt failed the lite English/no-code/no-math filter")

    type_phrases = _official_type_phrases(official_path)
    jaccard = {}
    for iid, templates in TEMPLATES.items():
        source_prompts = type_phrases.get(iid, [])
        jaccard[iid] = round(max((fivegram_jaccard(t.phrase.replace("__TASK__", ""), p)
                                  for t in templates for p in source_prompts), default=0.0), 6)
    if max(jaccard.values(), default=0.0) >= 0.25:
        raise RuntimeError("a paraphrase template has excessive 5-gram Jaccard with an official IFEval phrasing")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as f:
        for row in fixture_rows:
            f.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
    report = {
        "fixture": str(out_path), "rows": len(fixture_rows), "seed": seed,
        "constraints": sum(len(row["instruction_id_list"]) for row in fixture_rows),
        "row_constraint_counts": dict(sorted(Counter(len(row["instruction_id_list"]) for row in fixture_rows).items())),
        "candidate_rows": len(candidates), "candidate_filter_rejects": filter_rejects,
        "rejected_for_any_8gram_hit": len(contaminated),
        "rejected_for_ifeval_8gram_hit": len(official_hits),
        "rejected_for_training_8gram_hit": len(training_hits),
        "source_prompt_counts": source_counts,
        "accepted_max_word8gram_overlap": {"ifeval_541": 0, "training": 0},
        "max_5gram_jaccard_constraint_vs_ifeval_by_type": jaccard,
        "instruction_type_mix": _mix_table(reference_counts, fixture_rows),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--official", type=Path, default=DEFAULT_PRIVATE / "ifeval_input_data.jsonl")
    ap.add_argument("--ifc1-sft", type=Path, default=DEFAULT_PRIVATE / "ifc1_verified_sft.jsonl")
    ap.add_argument("--ifc2-sft", type=Path, default=DEFAULT_PRIVATE / "ifc2_verified_sft.jsonl")
    ap.add_argument("--teacher-pairs", type=Path, default=DEFAULT_PRIVATE / "teacher_pairs_ifc12_train.jsonl")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--lite", type=Path, default=DEFAULT_LITE)
    ap.add_argument("--ext", type=Path, default=DEFAULT_EXT)
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--candidates-per-slot", type=int, default=16)
    args = ap.parse_args()
    build(args.official, args.ifc1_sft, args.ifc2_sft, args.teacher_pairs, args.out,
          args.lite, args.ext, args.rows, args.seed, args.candidates_per_slot)


if __name__ == "__main__":
    main()
