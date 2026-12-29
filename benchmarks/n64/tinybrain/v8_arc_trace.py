"""Replay frozen V8 ARC32 CPU/CUDA decision prefixes and compare numerical taps."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess

import v8_arc_cuda as cuda

GPU_PINS = {
    "native": "2bd60aa186dfc8530bb08322f0b0b41d076eb1365d385639d8aecfe845a58993",
    "tied": "3736ca79e6d8b0ab2f7e81bd5263015b124e3fb946393ff0545702984eb807fa",
}

STAGES = (
    "inp_embd", "attn_norm", "q_proj", "k_proj", "v_proj", "Qcur", "Kcur",
    "kqv_out", "attn_out", "ffn_norm", "ffn_moe_logits", "routes",
    "ffn_moe_gate", "ffn_moe_up", "ffn_moe_down", "ffn_moe_out", "logits",
)

CPP = r"""
static std::string stage(const ggml_tensor *t) {
    std::string name(t->name);
    const auto sep = name.rfind('-');
    const auto base = name.substr(0, sep);
    if (base == "Qcur" || base == "Kcur" || base == "Vcur") {
        if (t->op == GGML_OP_MUL_MAT)
            return std::string(1, std::tolower(name[0])) + "_proj" + name.substr(sep);
        return t->op == GGML_OP_ROPE ? name : "";
    }
    if (base == "ffn_moe_argsort") return "routes" + name.substr(sep);
    if (name == "embd") return "inp_embd";
    if (name.find(" (") != std::string::npos) return "";
    if (base == "attn_norm" || base == "kqv_out" ||
        base == "attn_out" || base == "ffn_norm" || base == "ffn_moe_logits" ||
        base == "ffn_moe_gate" || base == "ffn_moe_up" || base == "ffn_moe_down" ||
        base == "ffn_moe_out") return name;
    return "";
}

struct Trace {
    static bool collect(ggml_tensor *t, bool ask, void *) {
        const auto name = stage(t);
        if (name.empty()) return false;
        if (ask) return true;
        std::vector<unsigned char> bytes(ggml_nbytes(t));
        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
        if (name.rfind("routes-", 0) == 0) {
            assert(t->type == GGML_TYPE_I32 && t->ne[0] >= 4 && t->nb[0] == 4);
            assert(t->ne[2] == 1 && t->ne[3] == 1);
            std::printf("R\t%s", name.c_str());
            for (int64_t row = 0; row < t->ne[1]; ++row) {
                int32_t keys[4];
                std::memcpy(keys, bytes.data() + row*t->nb[1], sizeof(keys));
                for (auto key : keys) assert(key >= 0 && key < 24);
                std::printf("\t%d,%d,%d,%d", keys[0], keys[1], keys[2], keys[3]);
            }
            std::putchar('\n');
        } else {
            assert(t->type == GGML_TYPE_F32);
            tensor(name, bytes.data(), t->ne, t->nb);
        }
        return true;
    }

    // Hash exact float bits in logical order. Stride padding is ignored.
    static void tensor(const std::string &name, const unsigned char *bytes,
                       const int64_t *ne, const size_t *nb) {
        uint64_t hash = 14695981039346656037ULL;
        double sum2 = 0;
        const int64_t n = ne[0]*ne[1]*ne[2]*ne[3];
        float maximum = 0;
        float samples[9]{};
        int64_t j = 0;
        for (int64_t l = 0; l < ne[3]; ++l)
            for (int64_t k = 0; k < ne[2]; ++k)
                for (int64_t r = 0; r < ne[1]; ++r)
                    for (int64_t c = 0; c < ne[0]; ++c, ++j) {
                        uint32_t bits;
                        std::memcpy(&bits, bytes+l*nb[3]+k*nb[2]+r*nb[1]+c*nb[0], 4);
                        hash = (hash ^ bits) * 1099511628211ULL;
                        float value;
                        std::memcpy(&value, &bits, 4);
                        assert(std::isfinite(value));
                        sum2 += double(value)*value;
                        maximum = std::max(maximum, std::abs(value));
                        for (int s = 0; s < 9; ++s)
                            if (j == (n-1)*s/8) samples[s] = value;
                    }
        std::printf("T\t%s\t%lld,%lld,%lld,%lld\t%016llx\t%.17g\t%.9g",
                    name.c_str(), (long long)ne[0], (long long)ne[1], (long long)ne[2],
                    (long long)ne[3], (unsigned long long)hash, std::sqrt(sum2/n), maximum);
        for (float value : samples) std::printf("\t%.9g", value);
        std::putchar('\n');
    }
};

static const char *stop_at(Model &model, int id, std::string &body, bool budget_spent) {
    if (stop(id)) return "eos";
    for (char ch : model.piece(id)) {
        if (ch == '\n' && visible(body)) return "lf";
        body += ch;
    }
    return budget_spent ? "cap" : "running";
}

static int replay(const char *file, const std::string &wire, bool traced) {
    Trace trace;
    Model model(file, traced ? &trace : nullptr, Trace::collect);
    std::istringstream stream(wire);
    int question, n, m;
    while (stream >> question >> n >> m) {
        assert(n > 0 && m > 0 && n + m <= cap);
        IDs prompt(n), keep(m), past;
        for (auto seq : {&prompt, &keep})
            for (auto &id : *seq) {
                if (!(stream >> id) || id < 0 || id >= vocab) return 3;
            }
        std::string body;
        for (int j = 0; j < m; ++j) {
            std::printf("%c\t%d\t%d\n", traced ? 'P' : 'B', question, j);
            const float *p = model.step(prompt, past);
            int first = top(p), second = first == 0 ? 1 : 0;
            for (int i = 0; i < vocab; ++i)
                if (i != first && p[i] > p[second]) second = i;
            const int64_t ne[4] = {vocab, 1, 1, 1};
            const size_t nb[4] = {4, 4*vocab, 4*vocab, 4*vocab};
            Trace::tensor("logits", reinterpret_cast<const unsigned char *>(p), ne, nb);
            auto end = stop_at(model, first, body, n+j+1 == cap);
            std::printf("D\t%d\t%d\t%.9g\t%.9g\t%s\n",
                        first, second, p[first], p[second], end);
            if (first != keep[j] || std::strcmp(end, "running")) break;
            past.push_back(keep[j]);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 1) return 0;
    if (argc != 2) return 2;
    std::ostringstream wire;
    wire << std::cin.rdbuf();
    llama_backend_init();
    int result = replay(argv[1], wire.str(), false);
    if (!result) result = replay(argv[1], wire.str(), true);
    llama_backend_free();
    return result;
}
"""


def cases(cpu, gpu):
    if [c[0] for c in cpu] != [c[0] for c in gpu]:
        raise ValueError("Saved case order differs")
    for i, (a, b) in enumerate(zip(cpu, gpu, strict=True)):
        key, prompt, left, left_stop = a
        _, other_prompt, right, right_stop = b
        if (prompt != other_prompt or not prompt or not left or not right
                or len(prompt) + max(len(left), len(right)) > 128):
            raise ValueError(f"{key}: different prompt or invalid saved budget")
        mismatch = next((j for j, (x, y) in enumerate(zip(left, right)) if x != y), None)
        if mismatch is None and (len(left) != len(right) or left_stop != right_stop):
            raise ValueError(f"{key}: unequal saved stops on identical decision prefix")
        count = len(left) if mismatch is None else mismatch + 1
        yield (i, key, prompt, left[:count], right[:count],
               left_stop if count == len(left) else "running",
               right_stop if count == len(right) else "running", mismatch)


def saved_rows(control):
    return [(c["id"], c["free"]["prompt_ids"], c["free"]["generated_ids"], c["free"]["stop"])
            for c in control["cases"]]


def pin(path):
    return subprocess.check_output(["zhash", path], text=True).split()[0]


def parse(raw, jobs, backend):
    records = {}
    baseline = {}
    for line in raw.splitlines():
        kind, name, *fields = line.split("\t")
        if kind in {"P", "B"}:
            store = records if kind == "P" else baseline
            key = (int(name), int(fields[0]))
            if key in store:
                raise ValueError("Repeated prefix")
            rec = store[key] = dict(tensors={}, routes={})
        elif kind == "D":
            rec["decision"] = [int(name), int(fields[0]), *map(float, fields[1:3]), fields[3]]
        elif kind == "R":
            rec["routes"][name] = [list(map(int, value.split(","))) for value in fields]
        elif kind == "T":
            if name in rec["tensors"]:
                raise ValueError(f"Ambiguous tensor tap {name}")
            rec["tensors"][name] = [fields[0], fields[1], *map(float, fields[2:])]
        else:
            raise ValueError(f"Unknown trace record {kind}")
    result = []
    for index, key, prompt, left, right, lstop, rstop, mismatch in jobs:
        ids, end = (left, lstop) if backend == "cpu" else (right, rstop)
        prefixes = []
        for j, token in enumerate(ids):
            rec = records.pop((index, j))
            base = baseline.pop((index, j))
            expected_stop = end if j == len(ids)-1 else "running"
            for label, value in (("plain", base), ("traced", rec)):
                actual, *_, stop = value["decision"]
                if actual != token or stop != expected_stop:
                    raise ValueError(f"{backend} {key} prefix {j}: {label} decision/stop differs from frozen")
            rec["plain_logits_equal"] = base["tensors"]["logits"][:2] == rec["tensors"]["logits"][:2]
            rec["plain_logits"] = base["tensors"]["logits"]
            rec["plain_decision"] = base["decision"]
            for layer in range(12):
                rows = len(prompt) if j == 0 and layer < 11 else 1
                if len(rec["routes"][f"routes-{layer}"]) != rows:
                    raise ValueError(f"{backend} {key} prefix {j}: bad route row count")
            prefixes.append(dict(index=j, input_id=prompt[-1] if j == 0 else ids[j-1], **rec))
        result.append(dict(id=key, prompt_ids=prompt, saved_first_unequal_index=mismatch,
                           prefixes=prefixes))
    if records or baseline:
        raise ValueError("Unexpected prefixes")
    return result


def run(arm, backend, cpp, revision, cpu_pin, gpu_pin, cpu):
    import contextlib
    import io

    cli = argparse.ArgumentParser()
    cli.add_argument("--compile-only", action="store_true")
    cli.add_argument("--case", type=int)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if subprocess.check_output(["git", "-C", Path.home() / "llama.cpp", "rev-parse", "HEAD"],
                               text=True).strip() != revision:
        raise ValueError("Different reader")
    if args.compile_only:
        assert execute(cpp, [], "", 1) == ""
        return
    if backend == "cuda":
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one GPU in the allocation")
    gpu_path = Path(f"/mnt/d/t64/v8-{arm}-arc32-20261228/arc.json")
    if pin(gpu_path) != gpu_pin:
        raise ValueError("Different saved CUDA trace")
    gpu = json.loads(gpu_path.read_bytes())
    for key, value in dict(arm=arm, context=128, expert_count=4, kv="F16",
                           flash="auto", reference=cpu_pin, engine=revision).items():
        if gpu[key] != value:
            raise ValueError(f"Different saved CUDA {key}")
    jobs = list(cases(cpu, saved_rows(gpu)))
    if args.case is not None:
        if not 0 <= args.case < len(jobs):
            cli.error("--case requires a zero-based frozen row index")
        jobs = [jobs[args.case]]
    wire = "".join(" ".join(map(str, (i, len(p), len(left), *p, *(left if backend == "cpu" else right))))
                   + "\n" for i, _, p, left, right, *_ in jobs)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if arm == "native":
            native(cpp, wire)
        else:
            score(cpp, wire, revision)
    data = dict(arm=arm, backend=backend, engine=revision, cpu_pin=cpu_pin, gpu_pin=gpu_pin,
                cases=parse(buf.getvalue(), jobs, backend))
    if args.output:
        with args.output.open("x") as f:
            json.dump(data, f, separators=(",", ":"))
    else:
        print(json.dumps(data, separators=(",", ":")))


def emit(arm, backend):
    suffix, cpu_pin = ("", cuda.tied.CONTROL) if arm == "native" else ("-tied", cuda.Q4_CONTROL)
    path = cuda.HOME / f"v8-arc32{suffix}-20261228/result.json"
    if pin(path) != cpu_pin:
        raise ValueError("Different saved CPU trace")
    cpu = json.loads(path.read_bytes())
    revision = cpu.get("engine") or cpu["llama_revision"]
    model = (cuda.HERE / "weight_pair.cpp").read_text()
    common = inspect.getsource(cuda.tied.execute)
    swap = cuda.replace_once
    model = swap(model, "Routes *capture=nullptr", "void *capture=nullptr")
    model = swap(model, ": routes(capture)", ": routes(nullptr)")
    model = swap(model, "if (routes) {\n            p.cb_eval", "if (capture) {\n            p.cb_eval")
    model = swap(model, "p.cb_eval_user_data = routes;", "p.cb_eval_user_data = capture;")
    if backend == "cuda":
        model = swap(model, "m.n_gpu_layers = 0;", "m.n_gpu_layers = 99;")
        model = swap(model, "p.offload_kqv = false;", "p.offload_kqv = true;")
        common = swap(common, 'CUDA_VISIBLE_DEVICES="",', '')
    cpp = "#define T64_WEIGHT_MODEL_ONLY\n" + model + cuda.tied.CPP.split("int main(")[0] + CPP
    code = "import argparse,json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
    code += f"MODEL=Path({str(cuda.q4.MODEL)!r})\nLAYOUTS={cuda.LAYOUTS!r}\n"
    for key in "IMAGE_BYTES LIB LIB_PIN VALUES TIED DOWN Q4 F16_BLOB BLOB".split():
        code += f"{key}={getattr(cuda.q4, key)!r}\n"
    funcs = (cuda.mixed_models, cuda.q4.size, cuda.q4.assemble, cuda.tied.score, cuda.native,
             cases, saved_rows, pin, parse, run)
    code += common + "\n".join(map(inspect.getsource, funcs))
    code += f"\nrun({arm!r},{backend!r},{cpp!r},{revision!r},{cpu_pin!r},{GPU_PINS[arm]!r},{saved_rows(cpu)!r})\n"
    compile(code, "v8-arc-trace", "exec")
    print(code)


def compare(cpu, gpu):
    for field in ("arm", "engine", "cpu_pin", "gpu_pin"):
        if cpu[field] != gpu[field]:
            raise ValueError(f"Different replay {field}")
    if (cpu["backend"], gpu["backend"]) != ("cpu", "cuda"):
        raise ValueError("Pass CPU trace first")
    first = []
    for a, b in zip(cpu["cases"], gpu["cases"], strict=True):
        for field in ("id", "prompt_ids", "saved_first_unequal_index"):
            if a[field] != b[field]:
                raise ValueError(f"Different replay case {field}")
        item = dict(id=a["id"], saved_first_unequal_index=a["saved_first_unequal_index"],
                    first_by_stage={}, first_tap=None, missing_taps=[], observer_effect=[])
        for x, y in zip(a["prefixes"], b["prefixes"], strict=True):
            if (x["index"], x["input_id"]) != (y["index"], y["input_id"]):
                raise ValueError("Different replay prefix")
            for backend, trace in (("cpu", x), ("cuda", y)):
                if not trace["plain_logits_equal"]:
                    item["observer_effect"].append(dict(backend=backend, prefix=trace["index"]))
            if x["plain_logits"][:2] != y["plain_logits"][:2]:
                item.setdefault("first_plain_logits_difference", x["index"])
            xt, yt = (z["tensors"] | z["routes"] for z in (x, y))
            taps = ["inp_embd", *(f"{stage}-{layer}" for layer in range(12)
                                 for stage in STAGES[1:-1]), "logits"]
            missing = set(taps) - (xt.keys() & yt.keys())
            item["missing_taps"] = sorted(set(item["missing_taps"]) | missing)
            for name in taps:
                if name not in xt or name not in yt:
                    continue
                stage = name.split("-")[0]
                before, after = xt[name], yt[name]
                if stage == "routes":
                    if before == after:
                        continue
                    row = next(i for i, (u, v) in enumerate(zip(before, after, strict=True)) if u != v)
                    detail = dict(row=row, cpu=before[row], cuda=after[row])
                else:
                    if before[:2] == after[:2]:
                        continue
                    if before[0] != after[0]:
                        raise ValueError(f"Different tensor shape {name}")
                    detail = dict(cpu_rms=before[2], cuda_rms=after[2],
                                  sampled_max_abs=max(abs(u-v) for u, v in zip(before[4:], after[4:], strict=True)))
                    if name == "logits":
                        detail.update(cpu_top=x["decision"], cuda_top=y["decision"])
                record = dict(prefix=x["index"], tap=name, **detail)
                if item["first_tap"] is None:
                    item["first_tap"] = record
                item["first_by_stage"].setdefault(stage, record)
        first.append(item)
    return first


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest="mode", required=True)
    trace = mode.add_parser("emit")
    trace.add_argument("arm", choices=("native", "tied"))
    trace.add_argument("backend", choices=("cpu", "cuda"))
    diff = mode.add_parser("compare")
    diff.add_argument("cpu", type=Path)
    diff.add_argument("cuda", type=Path)
    args = cli.parse_args()
    if args.mode == "emit":
        emit(args.arm, args.backend)
    else:
        print(json.dumps(compare(json.loads(args.cpu.read_bytes()), json.loads(args.cuda.read_bytes()))))
