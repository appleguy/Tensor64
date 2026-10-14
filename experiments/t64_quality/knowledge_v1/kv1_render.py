#!/usr/bin/env python3
"""knowledge_v1 step 1b (render): Wikidata core-property facts -> multi-paraphrase fact documents.

Per entity and per fact: >=4 statement paraphrases + 2 short Q/A pairs, all lines shuffled within the
document (seeded, order differs per document); DOCS_PER_ENTITY documents per entity with different
template draws. 10% of entities (seeded hash) are held out and written to a separate file; they are never
part of the trainable corpus. Pure CPU templating, no LLM.
Usage: kv1_render.py WD_ENTITIES.jsonl LABELS.json OUTDIR [--seed 64] [--docs-per-entity 2]
"""
from __future__ import annotations
import argparse, hashlib, json, random, re
from pathlib import Path

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
# relation-noun properties: "X's REL is Y" family
REL = {"P36": "capital", "P37": "official language", "P30": "continent", "P38": "currency",
       "P35": "head of state", "P6": "head of government", "P17": "country", "P495": "country of origin",
       "P282": "writing system", "P364": "original language", "P407": "language", "P136": "genre",
       "P641": "sport", "P27": "country of citizenship", "P159": "headquarters location",
       "P170": "creator", "P50": "author", "P175": "performer", "P57": "director", "P86": "composer",
       "P112": "founder", "P61": "discoverer or inventor", "P178": "developer", "P176": "manufacturer",
       "P138": "namesake", "P22": "father", "P25": "mother", "P26": "spouse", "P1412": "spoken language",
       "P121": "operator", "P1056": "product", "P1376": "seat"}
REL_Q = {"P36": "What is the capital of {s}?", "P37": "What is the official language of {s}?",
         "P30": "On which continent is {s}?", "P38": "What currency is used in {s}?",
         "P35": "Who is the head of state of {s}?", "P6": "Who is the head of government of {s}?",
         "P17": "In which country is {s}?", "P495": "What is the country of origin of {s}?",
         "P282": "What writing system does {s} use?", "P364": "What is the original language of {s}?",
         "P407": "In what language is {s} written?", "P136": "What is the genre of {s}?",
         "P641": "Which sport does {s} play?", "P27": "Of which country is {s} a citizen?",
         "P159": "Where is the headquarters of {s}?", "P170": "Who created {s}?", "P50": "Who wrote {s}?",
         "P175": "Who performed {s}?", "P57": "Who directed {s}?", "P86": "Who composed {s}?",
         "P112": "Who founded {s}?", "P61": "Who discovered or invented {s}?", "P178": "Who developed {s}?",
         "P176": "Which company manufactures {s}?", "P138": "After whom or what is {s} named?",
         "P22": "Who is the father of {s}?", "P25": "Who is the mother of {s}?", "P26": "Who is the spouse of {s}?",
         "P1412": "Which languages does {s} speak?", "P121": "Who operates {s}?",
         "P1056": "What does {s} produce?", "P1376": "Of what is {s} the capital?"}
REL_STMT = ["The {r} of {s} is {o}.", "{o} is the {r} of {s}.", "{s}'s {r} is {o}.",
            "For {s}, the {r} is {o}.", "If you ask about the {r} of {s}, the answer is {o}.",
            "{s} has {o} as its {r}.", "Fact: {s} - {r}: {o}."]
# verb-phrase properties: (statement templates, [(question, answer)]) with {s}, {o}, {be}
VERB = {
    "P19": (["{s} was born in {o}.", "The birthplace of {s} is {o}.", "{o} is where {s} was born.",
             "{s} came into the world in {o}.", "Born in {o}: {s}.", "{s} is a native of {o}."],
            [("Where was {s} born?", "{s} was born in {o}."), ("What is the birthplace of {s}?", "{o}.")]),
    "P20": (["{s} died in {o}.", "The place of death of {s} is {o}.", "{o} is where {s} died.",
             "{s} passed away in {o}.", "Death place of {s}: {o}."],
            [("Where did {s} die?", "{s} died in {o}."), ("What is the place of death of {s}?", "{o}.")]),
    "P131": (["{s} is located in {o}.", "{s} lies within {o}.", "You can find {s} in {o}.",
              "{o} is the administrative area that contains {s}.", "The location of {s} is {o}.",
              "{s} is part of the administrative area of {o}."],
             [("Where is {s} located?", "{s} is located in {o}."), ("In which administrative area is {s}?", "{o}.")]),
    "P361": (["{s} is part of {o}.", "{o} includes {s} as a part.", "{s} belongs to {o}.",
              "{s} forms part of {o}.", "One part of {o} is {s}."],
             [("What is {s} a part of?", "{s} is part of {o}."), ("Of what larger whole is {s} a part?", "{o}.")]),
    "P279": (["{s} is a kind of {o}.", "{s} is a subclass of {o}.", "Every {s} is {oa}.",
              "{o} is a broader category that includes {s}.", "In classification, {s} falls under {o}."],
             [("What broader category does {s} belong to?", "{o}."), ("{s} is a kind of what?", "{s} is a kind of {o}.")]),
    "P69": (["{s} was educated at {o}.", "{s} studied at {o}.", "{o} is where {s} was educated.",
             "The education of {s} took place at {o}.", "{s} attended {o}."],
            [("Where was {s} educated?", "{s} was educated at {o}."), ("Which school did {s} attend?", "{o}.")]),
    "P108": (["{s} worked for {o}.", "{o} was an employer of {s}.", "{s} was employed by {o}.",
              "Among the employers of {s} is {o}.", "{s} had a job at {o}."],
             [("Who employed {s}?", "{o}."), ("For whom did {s} work?", "{s} worked for {o}.")]),
    "P463": (["{s} is a member of {o}.", "{s} belongs to {o}.", "{o} counts {s} among its members.",
              "Membership: {s} - {o}.", "{s} has been a member of {o}."],
             [("Of what is {s} a member?", "{s} is a member of {o}."), ("Which group does {s} belong to?", "{o}.")]),
    "P166": (["{s} received the {o}.", "{s} won the {o}.", "The {o} was awarded to {s}.",
              "Among the awards of {s} is the {o}.", "{s} was honored with the {o}."],
             [("Which award did {s} receive?", "The {o}."), ("What honor was given to {s}?", "{s} received the {o}.")]),
    "P47": (["{s} shares a border with {o}.", "{s} borders {o}.", "Next to {s} lies {o}.",
             "{o} is a neighbor of {s}.", "The neighbors of {s} include {o}."],
            [("What does {s} border?", "{s} borders {o}."), ("Which places are next to {s}?", "{o}.")]),
    "P150": (["{s} is divided into {o}.", "The administrative divisions of {s} include {o}.",
              "{o} are located within {s}.", "{s} contains the divisions {o}.", "Parts of {s}: {o}."],
             [("Into what is {s} divided?", "{o}."), ("Which divisions does {s} contain?", "{s} contains {o}.")]),
    "P527": (["{s} consists of {o}.", "{o} are parts of {s}.", "{s} is made up of {o}.",
              "The components of {s} include {o}.", "{s} has the parts {o}."],
             [("What are the parts of {s}?", "{o}."), ("Of what does {s} consist?", "{s} consists of {o}.")]),
}
MAXV = {"P31": 3, "P106": 4, "P47": 4, "P150": 4, "P527": 4, "P463": 3, "P166": 3, "P37": 3, "P69": 2, "P108": 2,
        "P1412": 3, "P136": 3, "P641": 2, "P26": 2, "P27": 2, "P36": 2}  # list-valued properties; all others use one value
ART = {"P31": "{s} {be} {oa}.", "P106": "{s} {be} {oa}."}
P31_T = ["{s} {be} {oa}.", "{s} is an instance of {o}.", "What kind of thing is {s}? It {be} {oa}.",
         "In short, {s} {be} {oa}.", "{s} can be described as {oa}.", "{s} belongs to the class {o}."]
P106_T = ["{s} {be} known as {oa}.", "The occupation of {s}: {o}.", "{s} works or worked as {oa}.",
          "{s}'s profession {be} {o}.", "By occupation, {s} {be} {oa}.", "{oa_cap} - that {be_it} {s}."]
TIME_T = {  # property -> (statement templates, questions (q,a))
    "P569": (["{s} was born {p} {d}.", "The date of birth of {s} is {d}.", "{d} is the birth date of {s}.",
              "{s} was born {p} {d}.", "Birth date: {s}, {d}."],
             [("When was {s} born?", "{s} was born {p} {d}."), ("What is the date of birth of {s}?", "{d}.")]),
    "P570": (["{s} died {p} {d}.", "The date of death of {s} is {d}.", "{d} is the death date of {s}.",
              "{s} passed away {p} {d}.", "Death date: {s}, {d}."],
             [("When did {s} die?", "{s} died {p} {d}."), ("What is the date of death of {s}?", "{d}.")]),
    "P571": (["{s} was founded {p} {d}.", "The inception of {s} was {d}.", "{d} is when {s} began.",
              "{s} came into existence {p} {d}.", "Start: {s}, {d}."],
             [("When was {s} founded?", "{s} was founded {p} {d}."), ("When did {s} begin?", "{d}.")]),
    "P576": (["{s} was dissolved {p} {d}.", "{s} ended {p} {d}.", "{d} is when {s} ceased to exist.",
              "The dissolution of {s} was {d}.", "End: {s}, {d}."],
             [("When did {s} end?", "{s} ended {p} {d}."), ("When was {s} dissolved?", "{d}.")]),
    "P577": (["{s} was published {p} {d}.", "{s} was first released {p} {d}.", "The publication date of {s} is {d}.",
              "{d} is when {s} first came out.", "Release: {s}, {d}."],
             [("When was {s} released?", "{s} was released {p} {d}."), ("When did {s} first come out?", "{d}.")]),
}
QTY_T = {
    "P1082": (["The population of {s} is {v}.", "{s} has a population of {v}.", "About {v} people live in {s}.",
               "{v} is the population of {s}.", "Population: {s} - {v}."],
              [("What is the population of {s}?", "{s} has a population of {v}."), ("How many people live in {s}?", "{v}.")]),
    "P2046": (["The area of {s} is {v}.", "{s} covers an area of {v}.", "{v} is the area of {s}.",
               "In size, {s} is {v}.", "Area: {s} - {v}."],
              [("What is the area of {s}?", "{s} has an area of {v}."), ("How large is {s}?", "{v}.")]),
    "P2044": (["The elevation of {s} is {v}.", "{s} lies at an elevation of {v}.", "{v} is the elevation of {s}.",
               "{s} is {v} above sea level.", "Elevation: {s} - {v}."],
              [("What is the elevation of {s}?", "{s} lies at {v}."), ("How high is {s}?", "{v}.")]),
}
CODE_DESC = re.compile(r"programming language|software|computer program|source code|file format|"
                       r"markup language|web framework|operating system|library for|algorithm", re.I)
PERSONA_DESC = re.compile(r"\bpersona\b|chatbot|virtual assistant", re.I)


def a_an(w):
    return ("an " if w[:1].lower() in "aeiou" else "a ") + w


def join(vals):
    vals = vals[:4]
    return vals[0] if len(vals) == 1 else ", ".join(vals[:-1]) + " and " + vals[-1]


def fmt_time(v, rng):
    t = v["time"]; p = v["prec"]
    m = re.match(r"([+-])(\d{4,})-(\d\d)-(\d\d)", t)
    if not m or p < 9:
        return None
    y = int(m.group(2)); mo = int(m.group(3)); d = int(m.group(4))
    ys = f"{y} BC" if m.group(1) == "-" else str(y)
    if p == 9 or mo == 0:
        return ys
    if p == 10 or d == 0:
        return f"{MONTHS[mo-1]} {ys}"
    return f"{d} {MONTHS[mo-1]} {ys}" if rng.random() < 0.5 else f"{MONTHS[mo-1]} {d}, {ys}"


def fmt_amount(a):
    x = float(a)
    return f"{int(x):,}" if x == int(x) else f"{x:,.2f}".rstrip("0").rstrip(".")


def entity_facts(ent, labels, rng):
    """Return list of fact dicts {stmts: [...], qas: [...]} (templates already filled except date/format draws)."""
    s = ent["label"]; cl = ent["claims"]
    dead = "P570" in cl
    be = "was" if dead else "is"
    out = []
    def L(v):
        lab = labels.get(v["q"])
        return None if lab is None or lab == s else lab  # drop self-referential values
    for pid, vals in cl.items():
        if pid in ("P31", "P106"):
            ls = [L(v) for v in vals if L(v)][:MAXV[pid]]
            if not ls:
                continue
            oa = join([a_an(x) for x in ls]); o = join(ls)
            T = P31_T if pid == "P31" else P106_T
            stm = [t.format(s=s, be=be, o=o, oa=oa, oa_cap=oa[0].upper() + oa[1:], be_it=be) for t in T]
            q = ("What is " + s + "?", f"{s} {be} {oa}.") if pid == "P31" else (f"What is the occupation of {s}?", f"{o}.")
            qs = [q, ("What kind of thing is " + s + "?" if pid == "P31" else f"What did {s} do for a living?",
                      f"{s} {be} {oa}." if pid == "P31" else f"{s} {be} {oa}.")]
            out.append({"pid": pid, "stmts": stm, "qas": qs}); continue
        if pid in TIME_T:
            d = fmt_time(vals[0], rng)
            if not d:
                continue
            st, qa = TIME_T[pid]
            p = "on" if re.match(r"\d{1,2} [A-Z]", d) or re.match(r"[A-Z][a-z]+ \d{1,2},", d) else "in"
            out.append({"pid": pid, "stmts": [t.format(s=s, d=d, p=p) for t in st],
                        "qas": [(q.format(s=s), a.format(s=s, d=d, p=p)) for q, a in qa]}); continue
        if pid in QTY_T:
            v = vals[0]
            if pid == "P1082":
                cands = [x for x in vals if x.get("amount")]
                v = max(cands, key=lambda x: x.get("pt") or "") if cands else v
            val = fmt_amount(v["amount"]) if v.get("amount") else None
            if not val:
                continue
            if v.get("unit"):
                ul = labels.get(v["unit"])
                if not ul:
                    continue
                val += " " + (ul if float(v["amount"]) == 1 or ul.endswith("s") else ul + "s")
            st, qa = QTY_T[pid]
            out.append({"pid": pid, "stmts": [t.format(s=s, v=val) for t in st],
                        "qas": [(q.format(s=s), a.format(s=s, v=val)) for q, a in qa]}); continue
        ls = [L(v) for v in vals if "q" in v and L(v)][:MAXV.get(pid, 1)]
        if not ls:
            continue
        o = join(ls)
        if pid in REL:
            r = REL[pid]
            q = REL_Q[pid].format(s=s)
            out.append({"pid": pid, "stmts": [t.format(s=s, r=r, o=o) for t in REL_STMT],
                        "qas": [(q, f"{o}."), (q, f"The {r} of {s} is {o}.")]}); continue
        if pid in VERB:
            st, qa = VERB[pid]
            oa = a_an(o)
            out.append({"pid": pid, "stmts": [t.format(s=s, o=o, oa=oa) for t in st],
                        "qas": [(q.format(s=s, o=o, oa=oa), a.format(s=s, o=o, oa=oa)) for q, a in qa]})
    return out


def render_doc(ent, facts, rng, k_stmt=4, k_qa=2, max_facts=14):
    s = ent["label"]
    if len(facts) > max_facts:
        facts = rng.sample(facts, max_facts)
    lines = []
    desc = ent.get("desc")
    if desc:
        lines.append(rng.choice([f"{s} is described as {desc}.", f"{s}: {desc}.", f"In brief, {s} is {desc}.",
                                 f"Q: What is {s}? A: {desc}."]))
    for f in facts:
        for t in rng.sample(f["stmts"], min(k_stmt, len(f["stmts"]))):
            lines.append(t)
        for q, a in rng.sample(f["qas"], min(k_qa, len(f["qas"]))):
            lines.append(rng.choice([f"Q: {q} A: {a}", f"Question: {q} Answer: {a}"]))
    rng.shuffle(lines)
    head = rng.choice([s, f"Facts about {s}", f"{s} - key facts", f"What to know about {s}"])
    return head + "\n\n" + "\n".join(lines)


def is_heldout(qid, seed):
    h = hashlib.sha256(f"kv1-heldout:{seed}:{qid}".encode()).digest()
    return int.from_bytes(h[:8], "big") % 100 < 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entities"); ap.add_argument("labels"); ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=64); ap.add_argument("--docs-per-entity", type=int, default=2)
    ap.add_argument("--min-facts", type=int, default=2)
    a = ap.parse_args()
    labels = json.loads(Path(a.labels).read_text(encoding="utf8"))
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    stats = {"entities_seen": 0, "no_qid": 0, "no_label": 0, "code_like_dropped": 0, "too_few_facts": 0,
             "heldout_entities": 0, "train_entities": 0, "train_docs": 0, "heldout_docs": 0, "facts_total": 0}
    seen_q = set()
    with open(out / "facts_docs_train.jsonl", "w", encoding="utf8") as ft, \
         open(out / "facts_docs_heldout_entities.jsonl", "w", encoding="utf8") as fh:
        for line in open(a.entities, encoding="utf8"):
            e = json.loads(line); stats["entities_seen"] += 1
            if not e.get("qid"):
                stats["no_qid"] += 1; continue
            if e["qid"] in seen_q:
                continue
            seen_q.add(e["qid"])
            if not e.get("label"):
                stats["no_label"] += 1; continue
            if CODE_DESC.search(e.get("desc") or "") or PERSONA_DESC.search(e.get("desc") or ""):
                stats["code_like_dropped"] += 1; continue
            rng = random.Random(f"{a.seed}:{e['qid']}")
            facts = entity_facts(e, labels, rng)
            if len(facts) < a.min_facts:
                stats["too_few_facts"] += 1; continue
            stats["facts_total"] += len(facts)
            held = is_heldout(e["qid"], a.seed)
            stats["heldout_entities" if held else "train_entities"] += 1
            for i in range(a.docs_per_entity):
                r = random.Random(f"{a.seed}:{e['qid']}:{i}")
                doc = {"qid": e["qid"], "title": e["title"], "source_group": e["qid"], "doc": i,
                       "text": render_doc(e, facts, r)}
                (fh if held else ft).write(json.dumps(doc, ensure_ascii=False) + "\n")
                stats["heldout_docs" if held else "train_docs"] += 1
    (out / "facts_render_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)

if __name__ == "__main__":
    main()
