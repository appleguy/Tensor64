"""Paired evidence practice and a held test of new names and question frames.

Each block of four rows covers the four relations in order. The four invented
names per row are two subjects and two answers. All are distinct and each
uses three KLM pieces with a leading space. Only rows 0..31 are for practice.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys


TRAIN_CONTEXTS = 32
NAMES = (
    "Yordor Sordel Darcan Pelven", "Yordal Ravrim Gelrel Jondin", "Dormel Sivrim Larmar Welven", "Dordon Yornor Gortis Larden",
    "Nornor Balven Randon Darden", "Gelrim Zenmar Vallen Sorven", "Hirron Ranrim Telven Sallak", "Dordel Pelmar Yortis Finlen",
    "Dordor Tirdel Fincan Gelto", "Faltis Valdin Tircan Sivmar", "Valris Finvin Nelron Kelsen", "Valdal Ransen Darmar Belrel",
    "Hirven Yormar Lardin Jonmar", "Finsen Belfen Cervek Gellen", "Hirdor Rankin Sivto Mersen", "Sivron Telsen Finkin Ballak",
    "Sorden Merrel Gellan Valdra", "Gornor Nelrel Yormel Dorsen", "Gorsen Hirdin Dardra Tirdon", "Sallen Gorrel Fallan Merrim",
    "Mermar Sivven Zenrel Norden", "Zendor Welto Salfen Cercan", "Finto Zendon Tirden Cerven", "Zenrim Rantis Dormar Teltis",
    "Finris Hirdon Yorrel Jonsen", "Merto Gelven Ravven Vallan", "Certis Nortis Jonrel Balrim", "Remkin Zento Mertis Welfen",
    "Ravron Zendra Gelron Valben", "Sormar Remmir Tellen Mermir", "Remdal Valfen Gelfen Sordra", "Randin Tavrel Gellak Mervor",
    "Yormir Keltis Salron Gelsen", "Welrim Ranmar Tirven Larmel", "Gordor Hirmar Zendel Dorrel", "Nordon Finfen Rannor Zenven",
    "Pelsen Remrin Belmar Zennor", "Tavmar Remvin Lumben Kelmar", "Telto Cermir Valnor Zencan", "Salkin Hirdal Tavron Randal",
    "Salrel Nelmar Welmar Zenden", "Nellen Gordra Ranven Tirmel", "Norron Valtis Darris Tellan", "Valvin Belrim Falsen Sornor",
    "Kelfen Dorven Mercan Tirdra", "Lardon Sorrel Gorto Zendal", "Finzan Remwen Nelven Valkin", "Remzan Sordon Jondor Gordel",
)

# Statement, two practice frames, and a third frame reserved for transfer.
FRAMES = (
    ("The {} ferry docks at {} pier.",
     "Where does the {} ferry dock?", "What is the name of the pier where the {} ferry docks?",
     "Name the pier the {} ferry pulls into."),
    ("The {} lantern is stored in the {} cabinet.",
     "Where is the {} lantern stored?", "Which cabinet holds the {} lantern?",
     "Name the cabinet to open if you need the {} lantern."),
    ("The {} courier is heading to {} depot.",
     "Where is the {} courier headed?", "Which depot is the {} courier going to?",
     "Name the depot that the {} courier is on the way to."),
    ("The {} parcel can be picked up at the {} kiosk.",
     "Where can you pick up the {} parcel?", "Which kiosk has the {} parcel available for pickup?",
     "Name the kiosk to visit when collecting the {} parcel."),
)


def examples(*, held, training_names=None):
    """Yield independent turns. The correct answer follows the mapping, never line order."""
    if training_names is not None and (held or len(training_names) != TRAIN_CONTEXTS):
        raise ValueError("Only the practice names can be regrouped")
    names = NAMES if training_names is None else training_names
    contexts = range(TRAIN_CONTEXTS, len(NAMES)) if held else range(TRAIN_CONTEXTS)
    for context in contexts:
        group, relation = divmod(context, len(FRAMES))
        statement, *questions = FRAMES[relation]
        first, second, a, b = names[context].split()
        subjects = first, second
        # Alternate familiar frames within each held relation. Ask the same
        # questions again in a novel wording, without changing the statements.
        for frame in ((group % 2, 2) if held else (0, 1)):
            for swap, reverse, who in product(range(2), repeat=3):
                labels = (b, a) if swap else (a, b)
                lines = [statement.format(s, key) for s, key in zip(subjects, labels, strict=True)]
                if reverse:
                    lines.reverse()
                question = questions[frame].format(subjects[who])
                prompt = "\n".join((*lines, f"Question: {question}", "Answer:"))
                yield dict(context=context, frame=frame, swap=swap, reverse=reverse, who=who,
                           prompt=prompt, answer=labels[who], foil=labels[1 - who])


def digest(payload):
    return subprocess.check_output(["zhash", "-"], input=payload).decode().split()[0]


def panel_id(rows):
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def check_support_pairs(rows):
    """Each subject and relation must switch support when the facts change owners."""
    axes = ("base", "assignment", "order", "subject", "role")
    cells = {tuple(row[k] for k in axes): row["answer"] for row in rows}
    bases = len(rows) // 16
    if (bases not in (8, 16) or len(cells) != len(rows) or len({r["id"] for r in rows}) != len(rows)
            or len({r["prompt"] for r in rows}) != len(rows)
            or cells.keys() != set(product(range(bases), range(2), range(2), range(2), range(2)))):
        raise ValueError("Expected 8 or 16 complete sets of distinct support questions")
    for (base, assignment, order, subject, role), answer in cells.items():
        other = cells[base, assignment ^ 1, order, subject, role]
        if ((answer is None) == (other is None)
                or (answer is None) == (cells[base, assignment, order, subject, role ^ 1] is None)
                or answer != cells[base, assignment, order ^ 1, subject, role]
                or answer != cells[base, assignment ^ 1, order, subject ^ 1, role]
                or (answer is not None and (not answer.strip() or answer.strip().casefold() == "unknown"))):
            raise ValueError("Expected a stable answer under reversal and a support switch across assignments")


VISITOR32 = "a6c4c16d8f561e65376623c900b5db915a9bd08cc8a5243aab69cfba19f9cbcb"
FULL_SPAN = "ed096993054a3ef3c5b9649be509edb3e359f7fd8359b0bf01ccd2941309380c"
FRONT_SPAN = "ead346793afa52b5d6b9d13aca2b6adb4d436de9926ff5f0f074d212cd2d9c5d"
SHORT_SPAN = "be223b2c00f9fdea6605f598d8b74c12386ece2fd5b6f1b1b6e36cb6821cd3c2"


def visitor_prompts(payload):
    """Native single-turn framing. Rubrics stay outside model inputs and output records."""
    rows = []
    for line in payload.decode("utf-8").splitlines():
        key, question, _rubric = line.split("\t")
        rows.append(dict(id=key, prompt=f"Question: {question}\nAnswer:"))
    if (len(rows) != 32 or len({r["id"] for r in rows}) != 32
            or any((a["id"][-2:], b["id"]) != ("-a", a["id"][:-1]+"b")
                   for a,b in zip(rows[::2], rows[1::2]))):
        raise ValueError("Expected 16 pairs of ordinary requests")
    return rows


def transfer_answers(lm, payload, expected, *, fit_cap=False, cap=None):
    """Greedy answers to paired prose, missing evidence or frozen ordinary requests."""
    if digest(payload) != expected:
        raise ValueError("Wrong prose transfer stream")
    if expected == VISITOR32:
        rows = visitor_prompts(payload)
    else:
        rows = [json.loads(line) for line in payload.splitlines()]
        if expected in (FULL_SPAN, FRONT_SPAN, SHORT_SPAN):
            # Both positions are supported. Keep the budget after moving or dropping the filler.
            if cap != 12:
                raise ValueError("Use the common 12-token span limit")
        elif rows and "assignment" in rows[0]:
            check_support_pairs(rows)
        else:
            cells = {(row["context"], row["subject"], row["swap"]) for row in rows}
            if len(rows) != 64 or cells != set(product(range(16), range(2), range(2))):
                raise ValueError("Expected both questions under both assignments for 16 contexts")
    prompts = [row["prompt"] for row in rows]
    sizes = [len(lm.tok_encode(prompt)) for prompt in prompts]
    # One common reply budget across the panel, independent of model outputs.
    if cap is None:
        cap = min(40, 128 - max(sizes)) if fit_cap else 40
    if not 1 <= cap <= 40 or any(not size or size + cap > 128 for size in sizes):
        raise ValueError("Prompt and full reply must fit 128 tokens")
    replies = lm.first_line(prompts, cap=cap)
    records = []
    for row, size, reply in zip(rows, sizes, replies, strict=True):
        length = len(reply["tokens"]) + int(reply["stop"] is not None)
        records.append(dict(**row, **reply, prompt_tokens=size, length=length))
    return dict(panel_sha256=expected, generated=len(records), cap=cap, records=records)


def held_answers(lm):
    from experiments.matched_score import answers
    rows = list(examples(held=True))
    # Only the two lines and question reach the model. Attach labels after generation.
    replies = answers(lm, [row["prompt"] for row in rows])
    return dict(panel_sha256=panel_id(rows), generated=len(replies), cap=40,
                records=[dict(**row, **reply) for row, reply in zip(rows, replies, strict=True)])


def main():
    from experiments.native_lm_eval import NativeLM
    from n1data.matched import VOCABS, vocabulary
    from training.identity import atomic_json, check_arm, sha256_file

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm", "stage", "l1", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    arm = check_arm(args.arm)
    receipt = json.loads((args.stage / "receipt.json").read_bytes())
    export = args.stage / "export/model.pt"
    if (vocabulary(arm["resolved"]) != VOCABS["klm4k"] or receipt["binding_sha"] != arm["binding_sha"]
            or sha256_file(export) != receipt["export_sha256"]):
        raise ValueError("Expected the selected KLM export and receipt")
    lm = NativeLM.from_export(args.arm, args.l1, export, sys.stdin.buffer.read(), batch_size=16)
    result = held_answers(lm)
    if arm["resolved"]["study"] == "s1-reply" and result["panel_sha256"] != receipt["panel_sha256"]:
        raise ValueError("Held prompts differ from the child recipe")
    atomic_json(args.out / "held16.json", dict(
        run_id=arm["run_id"], step=receipt["step"], export_sha256=receipt["export_sha256"],
        tokenizer_sha256=lm.vocab.sha256, manifest_sha256=arm["resolved"]["data_sha"],
        precision="bf16", **result))


if __name__ == "__main__":
    main()
