"""Replay saved option-free ARC prompts with Q4_K tied weights and optional Q4_K downs."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess

import v8_four_rank as q4
from v8_arc import CPP
from weight_pair import execute

CONTROL = "87caf46ca2c56a7abb02f974afd903bd7d9d77de6a1d3646b3289c295351291e"
MAIN = r"""
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    {
        Model model(argv[1]);
        int count;
        while (std::cin >> count) {
            if (count < 1 || count >= cap) return 3;
            IDs prompt(count);
            for (int &id : prompt)
                if (!(std::cin >> id) || id < 0 || id >= vocab) return 4;
            line("free", prompt, first_line(model, prompt));
        }
    }
    llama_backend_free();
}
"""


def score(cpp, wire, revision, down=False):
    import ctypes as ct
    llama = Path.home() / "llama.cpp"
    if subprocess.check_output(["git", "-C", llama, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError("ARC reader revision changed")
    sys.path.insert(0, str(llama / "gguf-py"))
    from gguf import GGUFReader
    paths = [MODEL.with_name(MODEL.name.replace("Q8_0", kind)) for kind in ("Q4_K_M", "F16", "Q8_0")]
    for path, pin in zip([*paths, LIB], [Q4, F16_BLOB, BLOB, LIB_PIN]):
        if subprocess.check_output(["zhash", path], text=True).split()[0] != pin:
            raise ValueError("Input pin changed")
    base, f16, q8 = [GGUFReader(str(path)) for path in paths]
    sources = base, {t.name:t for t in f16.tensors}, {t.name:t for t in q8.tensors}
    assert all(t.name != 'output.weight' for t in base.tensors)
    quant = ct.CDLL(LIB).quantize_row_q4_K_ref
    quant.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int64)
    quant.restype = None
    fd = os.memfd_create("v8-arc-q4")
    try:
        assemble(fd, sources, quant, down)
        print(execute(cpp, [f"/proc/self/fd/{fd}"], wire, 1, (fd,)), end="")
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--down", action="store_true",
                        help="Also encode the six Q6_K expert down tensors from the F16 master")
    args = parser.parse_args()
    if subprocess.check_output(["zhash", args.reference], text=True).split()[0] != CONTROL:
        raise ValueError("Use the frozen 32-item V8 reference")
    ref = json.loads(args.reference.read_bytes())
    prompts = [r["free"]["prompt_ids"] for r in ref["cases"]]
    wire = "".join(" ".join(map(str, [len(p), *p])) + "\n" for p in prompts)
    cpp = "#define T64_WEIGHT_MODEL_ONLY\n" + Path(__file__).with_name("weight_pair.cpp").read_text()
    assert CPP.count("int main(") == 1
    cpp += CPP.split("int main(")[0] + MAIN
    names = "IMAGE_BYTES LIB LIB_PIN VALUES TIED DOWN Q4 F16_BLOB BLOB".split()
    code = "import os,struct,subprocess,sys\nfrom pathlib import Path\n"
    code += f"MODEL=Path({str(q4.MODEL)!r})\n"
    code += "".join(f"{key}={getattr(q4, key)!r}\n" for key in names)
    code += "\n".join(inspect.getsource(f) for f in (execute, q4.size, q4.assemble, score))
    code += f"\nscore({cpp!r}, {wire!r}, {ref['llama_revision']!r}, {args.down!r})\n"
    raw = subprocess.check_output(["fleet-ssh", "flux", "/mnt/d/t64/lmeval-20261226/venv/bin/python",
                                   "-B", "-"], input=code.encode()).decode()
    cases = []
    for r, row in zip(ref["cases"], raw.splitlines(), strict=True):
        kind, stop, prefix, reply, body = row.split("\t")
        ids = list(map(int, reply.split(",")))
        p = list(map(int, prefix.split(",")))
        assert kind == "free" and p == r["free"]["prompt_ids"] and len(ids)+len(p) <= 128
        cases.append(dict(id=r["id"], free=dict(stop=stop, prompt_ids=p, generated_ids=ids,
                                                text=bytes.fromhex(body).decode(errors="replace"), text_hex=body)))
    result = dict(reference=CONTROL, engine=ref["llama_revision"], table="Q4_K",
                  library=q4.LIB_PIN, master=q4.F16_BLOB, expert_count=4, kv="F16", context=128,
                  panel_zhash=ref["panel_zhash"], cases=cases)
    if args.down:
        result.update(down_q4_from_master=q4.DOWN, image_bytes=q4.size(True))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
