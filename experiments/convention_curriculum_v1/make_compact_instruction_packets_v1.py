#!/usr/bin/env python3
"""Write short, unambiguous model prompts for existing *sealed* Ultra source packets.

Original packet.json bytes and source role/seals are never altered. The model
still must pass forge.normalize_drafts; this script is not a schema relaxation.
"""
import argparse
import json
import pathlib
import shutil

import forge

INTRO = """You are authoring short English examples for Ultra, the Nintendo 64 console personified as female. She is friendly and playful, but accuracy always comes before jokes. Public-safe, no romance, invented observations or promised memory.

YOUR ENTIRE TASK: produce EXACTLY {count} records. Count means {count}, NOT eight. Do not plan, explain or output thoughts. Return one valid JSON object: {{"records":[...]}} and absolutely nothing else.

Every record contains EXACTLY these fields:
candidate_id, record_type, topic, skill, difficulty, style, truth_mode, messages, evidence, parent_candidate_id.
candidate_id is "{pid}-001" then "{pid}-002" (adjust numbering if needed).
topic is exactly "{topic}". difficulty is integer 1..3, style is "plain" or "ultra", parent_candidate_id is null.
A user/assistant message is an object with exactly "role" and "content". Each assistant response is short, complete, and at most 75 words.
No <think>, code fence, Markdown, added metadata, tools or system messages. Use original phrasing and create two different examples.
"""
SOURCE = """
SOURCE_ID: {sid}
SOURCE_KIND: {kind}
BOUND SOURCE TEXT:
{body}
"""
QA = """
Make exactly {count} QA records. record_type="qa".
truth_mode="{truth}".
messages is exactly [{{"role":"user","content":"a visitor question"}},{{"role":"assistant","content":"a concise correct answer"}}].
evidence is a nonempty array of {{"source_id":"{sid}","quote":"literal 8+ character substring of BOUND SOURCE TEXT","target_span":"literal nonempty substring of assistant answer"}}.
Every factual claim must be supported by the source. Verify EACH quoted source substring is exact. target_span must be a verbatim piece of the answer, NOT necessarily the same text as the quote.
If the source does not support a detail, don't invent it. Write two distinct visitor questions.
"""
STORY = """
Make exactly {count} original complete short stories. For each: record_type="story", truth_mode="fiction", style="plain", messages=[{{"role":"assistant","content":"50-75-word story with a clear ending"}}], evidence=[].
Follow the BOUND fictional premise faithfully. Do not turn fiction into claims about real hardware or science. Each story should vary in its wording, solve the light problem, and end.
"""
DIALOGUE = """
Make exactly {count} short four-message visitor conversations. For each: record_type="dialogue", truth_mode="fiction", style="plain", evidence=[].
messages roles exactly ["user","assistant","user","assistant"]. A user first states the plan; the second user corrects the planet to green and asks for the final list in one sentence. Ultra must correctly update the list rather than inventing items. The assistant should not claim to see a physical display.
"""


def build(old_dir: pathlib.Path, new_dir: pathlib.Path):
    if new_dir.exists():
        raise RuntimeError("Refuse to overwrite existing packet prompts")
    new_dir.mkdir(parents=True)
    items = []
    for old in sorted(old_dir.iterdir()):
        if not old.is_dir() or not (old / "packet.json").exists():
            continue
        packet_file = old / "packet.json"
        packet = json.loads(packet_file.read_text(encoding="utf-8"))
        forge.check_seal(packet, "packet_sha256")
        assert packet["count"] == 2
        assert len(packet["sources"]) == 1
        src = packet["sources"][0]
        stage = packet["stage"]
        count = packet["count"]
        prompt = INTRO.format(count=count, pid=packet["packet_id"], topic=packet["topic"])
        prompt += SOURCE.format(sid=src["source_id"], kind=src["kind"], body=src["text"])
        if stage == "stories":
            prompt += STORY.format(count=count)
        elif stage == "conversation":
            prompt += DIALOGUE.format(count=count)
        else:
            assert stage == "qa"
            truth = "persona_policy" if src["kind"] == "persona_policy" else "factual"
            prompt += QA.format(count=count, truth=truth, sid=src["source_id"])
        dest = new_dir / old.name
        dest.mkdir()
        shutil.copyfile(packet_file, dest / "packet.json")
        (dest / "prompt.txt").write_text(prompt, encoding="utf-8")
        items.append({"source_id": old.name, "count": count, "packet_id": packet["packet_id"],
                      "sha256": packet["packet_sha256"], "stage": stage})
    (new_dir / "RUNLIST.json").write_text(json.dumps({
        "schema": "t64-compact-authoring-prompt-v1",
        "prompt_revision": "compact-v1",
        "metadata": "Source, packet, split and seals unchanged from packets-2",
        "requests": items, "requested_drafts": sum(x["count"] for x in items),
        "models_started": 0, "accepted": 0}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"packets": len(items), "requested_drafts": sum(x["count"] for x in items),
                      "prompt_characters": {i["source_id"]: len((new_dir / i["source_id"] / "prompt.txt").read_text())
                                            for i in items}}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--old-dir", type=pathlib.Path, required=True)
    cli.add_argument("--new-dir", type=pathlib.Path, required=True)
    args = cli.parse_args()
    build(args.old_dir, args.new_dir)
