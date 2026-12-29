"""Emit one scheduled Flux GPU comparison against the matching frozen CPU prompts."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess

import v8_arc_tied as tied
import v8_four_rank as q4
from weight_mix import LAYOUTS, mixed_models

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[3] / "codesign/l1-20261211/cycle-12b-20261212/specialists/training-lead/attention-20261228"
Q4_CONTROL = "16be7d51fc807adccf6b87523ce60874e977256dde691dcfcd0c87d01e66d412"


def native(cpp, wire):
    paths = {"Q4": MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M")), "Q8": MODEL}
    for key, pin in (("Q4", Q4), ("Q8", BLOB)):
        if subprocess.check_output(["zhash", paths[key]], text=True).split()[0] != pin:
            raise ValueError("Different V8 weights")
    models, layouts, handles = mixed_models(paths, ["V8"])
    try:
        assert set(layouts["V8"]["swaps"]) == set(VALUES)
        print(execute(cpp, [str(models["V8"])], wire, 1, handles), end="")
    finally:
        for fd in handles:
            os.close(fd)


def run(arm, cpp, revision, reference, prompts, flash):
    from contextlib import redirect_stdout
    import io
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--compile-only", action="store_true")
    args = cli.parse_args()
    llama = Path.home() / "llama.cpp"
    if subprocess.check_output(["git", "-C", llama, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError("Different reader")
    if args.compile_only:
        # The argument check returns before llama_backend_init.
        assert execute(cpp, [], "", 1) == ""
        return
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU in the allocation")
    wire = "".join(" ".join(map(str, [len(p), *p])) + "\n" for _, p in prompts)
    buf = io.StringIO()
    with redirect_stdout(buf):
        if arm == "native":
            native(cpp, wire)
        else:
            score(cpp, wire, revision)
    cases = []
    for (key, prompt), row in zip(prompts, buf.getvalue().splitlines(), strict=True):
        kind, end, prefix, reply, body = row.split("\t")
        ids = list(map(int, reply.split(",")))
        assert kind == "free" and list(map(int, prefix.split(","))) == prompt
        assert len(ids) + len(prompt) <= 128 and end in ("eos", "lf", "cap")
        cases.append(dict(id=key, free=dict(stop=end, prompt_ids=prompt, generated_ids=ids,
                                          text=bytes.fromhex(body).decode(errors="replace"), text_hex=body)))
    counts = dict(n=len(cases), generated=sum(len(c["free"]["generated_ids"]) for c in cases),
                  capped=sum(c["free"]["stop"]=="cap" for c in cases))
    d = dict(arm=arm, reference=reference, engine=revision, context=128, expert_count=4,
             device=torch.cuda.get_device_name(0), kv="F16", flash=flash, cases=cases, counts=counts)
    args.output.mkdir(exist_ok=True)
    with (args.output / "arc.json").open("x") as f:
        json.dump(d, f)
    print(counts)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def emit(arm, no_flash):
    suffix, pin = ("", tied.CONTROL) if arm == "native" else ("-tied", Q4_CONTROL)
    path = HOME / f"v8-arc32{suffix}-20261228/result.json"
    if subprocess.check_output(["zhash", path], text=True).split()[0] != pin:
        raise ValueError("Wrong CPU reference")
    control = json.loads(path.read_bytes())
    prompts = [(c["id"], c["free"]["prompt_ids"]) for c in control["cases"]]
    assert len(prompts)==32
    revision = control.get("engine") or control["llama_revision"]
    cpp = "#define T64_WEIGHT_MODEL_ONLY\n" + (HERE / "weight_pair.cpp").read_text()
    cpp += tied.CPP.split("int main(")[0] + tied.MAIN
    cpp = replace_once(cpp, "m.n_gpu_layers = 0;", "m.n_gpu_layers = 99;")
    cpp = replace_once(cpp, "p.offload_kqv = false;", "p.offload_kqv = true;")
    if no_flash:
        cpp = replace_once(cpp, "p.offload_kqv = true;",
                           "p.offload_kqv = true; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;")
    cpp = replace_once(cpp, "if (argc != 2) return 2;", "if (argc == 1) return 0; if (argc != 2) return 2;")
    cpp = replace_once(cpp, "        Model model(argv[1]);",
                       "        assert(llama_supports_gpu_offload());\n        Model model(argv[1]);")
    common = replace_once(inspect.getsource(tied.execute), 'CUDA_VISIBLE_DEVICES="",', '')
    names = "IMAGE_BYTES LIB LIB_PIN VALUES TIED DOWN Q4 F16_BLOB BLOB".split()
    code = "import argparse,json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
    code += f"MODEL=Path({str(q4.MODEL)!r})\nLAYOUTS={LAYOUTS!r}\n"
    code += "".join(f"{key}={getattr(q4, key)!r}\n" for key in names)
    code += common + "\n".join(inspect.getsource(f) for f in
                                (mixed_models, q4.size, q4.assemble, tied.score, native, run))
    flash = "disabled" if no_flash else "auto"
    code += f"\nrun({arm!r}, {cpp!r}, {revision!r}, {pin!r}, {prompts!r}, {flash!r})\n"
    compile(code, "v8-arc-cuda", "exec")
    print(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("native", "tied"))
    parser.add_argument("--no-flash", action="store_true")
    args = parser.parse_args()
    emit(args.arm, args.no_flash)
