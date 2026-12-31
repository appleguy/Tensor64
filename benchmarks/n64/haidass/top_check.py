#!/usr/bin/env python3
"""Studio side of the first-pass PC test: builds top_states and top_miss on flux
like build_fixed.py, writes held-out prompts, packs the first-pass blocks and
runs the count. Needs haidass-fixed.bin there."""
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
from build_fixed import BUILD, CFLAGS, K, flux, source  # noqa: E402

BIG = "/mnt/d/t64/haidass-n64-20261230"
PY = "/mnt/d/t64/lmeval-20261226/venv/bin/python"
PROMPTS = [
    "How do plants make their food?", "Write a short poem about winter.",
    "What is the capital of Japan?", "Explain what a computer is to a child.",
    "Give me three tips for sleeping better.", "What is 17 plus 26?",
    "Tell me a story about a dog who finds a map.", "Why is the sky blue?",
    "Translate 'good morning' into French.", "How do I boil an egg?",
    "List five animals that live in the ocean.", "What causes the seasons?",
    "Write an email asking for a day off.", "Who wrote Romeo and Juliet?",
    "What is the difference between a lake and a river?",
    "Suggest a name for a small bakery.", "How does a bicycle stay upright?",
    "Summarize the water cycle in two sentences.",
    "Write a Python function that reverses a string.", "What should I pack for a camping trip?",
    "Why do we need to drink water?", "Describe your favorite season.",
    "What is a black hole?", "How can I learn a new language?",
]
def main():
    model_dir = (HERE / "check_fixed.py").read_text().split("MODEL_DIR = (", 1)[1].split(")", 1)[0]
    script = (
        "from transformers import AutoTokenizer\n"
        f"tok = AutoTokenizer.from_pretrained(({model_dir}), trust_remote_code=True, local_files_only=True)\n"
        "import json\n"
        f"golden = json.load(open('{BIG}/golden.json'))['prompts']\n"
        f"with open('{BUILD}/top-prompts.txt', 'w') as f:\n"
        "    for p in golden:\n"
        "        f.write(' '.join(map(str, p['prompt_ids'])) + '\\n')\n"
        f"    for text in {json.dumps(PROMPTS)}:\n"
        "        ids = [28, 1498, 314, 63, 17750, 92, 30, 11231, 199] + tok.encode(text, add_special_tokens=False)\n"
        "        ids += [28, 1498, 314, 63, 499, 92, 10718, 28, 1498, 314, 63, 17750, 92, 30, 549, 8231, 199]\n"
        "        f.write(' '.join(map(str, ids)) + '\\n')\n"
        "    assert golden[0]['prompt_ids'] == [28, 1498, 314, 63, 17750, 92, 30, 11231, 199] + tok.encode(\n"
        "        'What is the capital of France?', add_special_tokens=False) + [28, 1498, 314, 63, 499, 92, 10718,\n"
        "        28, 1498, 314, 63, 17750, 92, 30, 549, 8231, 199]\n")
    flux(f"mkdir -p {BUILD} && {PY} -", script)
    pc = "#define HD_PC\n#define HD_HEAD_HOOK\n#define TB_PK_HOST_TEST\n"
    model = subprocess.run([sys.executable, "-B", str(HERE / "gen_top.py")], check=True,
                           capture_output=True, text=True).stdout
    miss = (HERE / "top_miss.c").read_text().replace('#include "top_model.h"', model).replace(
        '#include "top_query.h"', (HERE / "top_query.h").read_text())
    units = {
        "kernel": "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n" + source(K / "q4_fold.c")
                  + "\n#undef reduce\n" + (HERE / "host_tile.c").read_text(),
        "model_hook": pc + source(HERE / "haidass_fixed.c"),
        "top_states": pc + source(HERE / "top_states.c"),
    }
    for name, text in units.items():
        flux(f"gcc {CFLAGS} -x c -c -o {BUILD}/{name}.o -", text)
    flux(f"gcc -o {BUILD}/top_states {BUILD}/kernel.o {BUILD}/model_hook.o {BUILD}/top_states.o -lm", "")
    flux(f"gcc {CFLAGS} -fopenmp -x c -o {BUILD}/top_miss - -lm", miss)
    flux(f"{PY} - {BIG}/haidass-fixed.bin {BUILD}/top.bin", (HERE / "top_pack.py").read_text())
    flux(f"{BUILD}/top_states {BIG}/haidass-fixed.bin {BUILD}/top-prompts.txt {BUILD}/top-states.bin && "
         f"{BUILD}/top_miss {BIG}/haidass-fixed.bin {BUILD}/top.bin {BUILD}/top-states.bin", "")


if __name__ == "__main__":
    main()
