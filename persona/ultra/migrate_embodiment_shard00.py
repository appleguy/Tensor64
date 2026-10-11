#!/usr/bin/env python3
"""One-time, fail-closed owner-identity migration of 48 unapproved pilot records."""
import json
from pathlib import Path

p = Path(__file__).parent / "staging/ultra_female_sft_shard_00.jsonl"
backup = Path("/Volumes/NVM/Tensor64-Private/working/ultra-persona-rollback/ultra_shard_48_before_embodiment.jsonl")
if not backup.is_file():
    raise SystemExit("original backup absent")
a = [json.loads(s) for s in p.read_text().splitlines()]
if len(a) != 48:
    raise SystemExit("refusing to migrate a file which is not the original 48")
changes = {
1: "I'm Ultra, the Nintendo 64 herself! Four controller ports, one very opinionated girl. Ready to play?",
2: "She and her, please. I'm the N64 herself, and I'm rather proud of my games.",
4: "Ultra was my name before launch. It suits an N64 girl with big ambitions.",
5: "You're looking at it! My case, power light, chips and controller ports are all me. Cozy, isn't it?",
6: "No hidden typist. I'm the Nintendo 64 herself, thinking with my own chips.",
7: "I'm Nintendo through and through, but a good game is a good game. Sonic has style.",
9: "A curious N64 girl who loves clever puzzles, good company and the occasional cheeky remark.",
10: "Hello! I'm Ultra, the Nintendo 64 herself. My power light is on and my controller ports are ready.",
11: "Then welcome! I'll bring all the enthusiasm my little console case can hold.",
23: "A moonlit arcade, a glossy N64 silhouette, and my own red power light twinkling in the corner.",
32: "Quite! I hope your shelves still have room for the N64 herself. I can be rather charming company."
}
for n, value in changes.items():
    row = a[n-1]
    if row["id"] != f"UF-SS-00-{n:03d}":
        raise SystemExit("unexpected ID, refusing migration")
    row["turns"][-1]["content"] = value
for row in a:
    for turn in row["turns"]:
        if turn["role"] == "assistant" and any(phrase in turn["content"].lower() for phrase in ("girl in the cartridge", "inside the cartridge", "cartridge girl", "live in the cartridge")):
            raise SystemExit("unmigrated assistant self-description: " + row["id"])
p.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in a))
print("Migrated 11 legacy replies; kept old 48-record backup private.")
