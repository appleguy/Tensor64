"""Replay the two frozen V8 prefills with a Q8_K oracle on CUDA attention projections."""
import argparse
import ast
import contextlib
import inspect
import io

from v8_arc_trace import emit

ORACLE = r"""
#include "ggml-cpu.h"
#include <dlfcn.h>

template<class Fn>
static Fn symbol(const char *name) {
    auto fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, name));
    if (!fn) throw std::runtime_error(std::string("Missing Flux library symbol ") + name);
    return fn;
}

struct Activation {
    std::vector<float> values;
    std::vector<float> sums;
};

static Activation cpu_pack(int tokens, const float *x) {
    constexpr int k = 768;
    using traits_fn = const ggml_type_traits_cpu * (*)(ggml_type);
    const auto *q8 = symbol<traits_fn>("ggml_get_type_traits_cpu")(GGML_TYPE_Q8_K);
    const auto unpack = symbol<ggml_to_float_t>("dequantize_row_q8_K");
    std::vector<unsigned char> q(ggml_row_size(GGML_TYPE_Q8_K, k));
    Activation a{std::vector<float>(tokens*k), std::vector<float>(tokens*k/32)};
    for (int token = 0; token < tokens; ++token) {
        float *row = a.values.data()+token*k;
        q8->from_float(x+token*k, q.data(), k);
        unpack(q.data(), row, k);
        for (int b=0; b<k/32; ++b)
            for (int i=0; i<32; ++i) a.sums[token*k/32+b] += row[b*32+i];
    }
    return a;
}

static Activation cuda_pack(int tokens, const void *x) {
    using Pack = void (*)(const void *, ggml_type, const int32_t *, void *, ggml_type,
                          int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *);
    const auto pack = symbol<Pack>("_Z22quantize_mmq_q8_1_cudaPKv9ggml_typePKiPvS1_llllllllP11CUstream_st");
    const auto alloc = symbol<int (*)(void **, size_t)>("cudaMalloc");
    const auto release = symbol<int (*)(void *)>("cudaFree");
    const auto copy = symbol<int (*)(void *, const void *, size_t, int)>("cudaMemcpy");
    const auto sync = symbol<int (*)()>("cudaDeviceSynchronize");
    constexpr int k = 768, padded = 1024, unit = 144;
    std::vector<unsigned char> bytes(tokens*(padded/128)*unit);
    void *dev = nullptr;
    assert(alloc(&dev, bytes.size()) == 0);
    pack(x, GGML_TYPE_F32, nullptr, dev, GGML_TYPE_Q4_K, k, k, tokens*k, tokens*k,
         padded, tokens, 1, 1, nullptr);
    const int status = sync();
    const int copied = status ? status : copy(bytes.data(), dev, bytes.size(), 2);
    assert(release(dev) == 0 && copied == 0);
    Activation a{std::vector<float>(tokens*k), std::vector<float>(tokens*k/32)};
    for (int u=0; u<k/128; ++u)
        for (int t=0; t<tokens; ++t) {
            const auto *src = bytes.data()+(u*tokens+t)*unit;
            for (int b=0; b<4; ++b) {
                ggml_fp16_t scale, sum;
                std::memcpy(&scale, src+4*b, 2);
                std::memcpy(&sum, src+4*b+2, 2);
                const float d = ggml_fp16_to_fp32(scale);
                a.sums[t*k/32+4*u+b] = ggml_fp16_to_fp32(sum);
                for (int j=0; j<32; ++j) {
                    int8_t q;
                    std::memcpy(&q, src+16+b*32+j, 1);
                    a.values[t*k+128*u+32*b+j] = d*q;
                }
            }
        }
    return a;
}

// Both arms use exactly this FP32 arithmetic. Read the Q4_K min offset
// separately because MMQ stores rounded scale and sum independently.
static void project(int outputs, int tokens, const unsigned char *weights,
                    const Activation &a, float *y) {
    constexpr int k = 768, stride = (k/256)*144;
    const auto dequant = ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float;
    std::vector<float> row(k), offset(k);
    std::vector<unsigned char> zeroed(stride);
    for (int w=0; w<outputs; ++w) {
        const auto *packed = weights+w*stride;
        dequant(packed, row.data(), k);
        std::memcpy(zeroed.data(), packed, stride);
        for (int block=0; block<k/256; ++block)
            std::fill_n(zeroed.data()+block*144+16, 128, 0);
        dequant(zeroed.data(), offset.data(), k);
        for (int t=0; t<tokens; ++t) {
            float value = 0;
            for (int b=0; b<k/32; ++b) {
                const int i=b*32;
                for (int j=0; j<32; ++j)
                    value += (row[i+j]-offset[i+j])*a.values[t*k+i+j];
                value += offset[i]*a.sums[t*k/32+b];
            }
            y[t*outputs+w] = value;
        }
    }
}

struct Oracle {
    int mode = 0;
    int replacements = 0;

    void replace(ggml_tensor *t, const std::string &name) {
        if (!mode || t->op != GGML_OP_MUL_MAT || t->src[0]->type != GGML_TYPE_Q4_K) return;
        if (name.rfind("q_proj-", 0) && name.rfind("k_proj-", 0) &&
            name.rfind("v_proj-", 0) && name.rfind("attn_out-", 0)) return;
        const auto *w = t->src[0];
        const auto *x = t->src[1];
        assert(t->buffer && !ggml_backend_buffer_is_host(t->buffer));
        assert(w->buffer && !ggml_backend_buffer_is_host(w->buffer));
        assert(x->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32);
        assert(w->ne[0] == x->ne[0] && w->ne[1] == t->ne[0] && x->ne[1] == t->ne[1]);
        for (auto *v : {w, x, static_cast<const ggml_tensor *>(t)})
            assert(v->ne[2] == 1 && v->ne[3] == 1 && ggml_is_contiguous(v));
        std::vector<unsigned char> weights(ggml_nbytes(w));
        std::vector<float> input(ggml_nelements(x)), output(ggml_nelements(t));
        ggml_backend_tensor_get(w, weights.data(), 0, weights.size());
        assert(x->ne[0] == 768 && (x->ne[1] == 22 || x->ne[1] == 23));
        assert(x->buffer && !ggml_backend_buffer_is_host(x->buffer));
        ggml_backend_tensor_get(x, input.data(), 0, 4*input.size());
        auto a = mode == 1 ? cpu_pack(x->ne[1], input.data()) : cuda_pack(x->ne[1], x->data);
        if (mode == 2)
            for (size_t i=0; i<input.size(); ++i)
                assert(std::isfinite(a.values[i]) && std::abs(a.values[i]-input[i]) < 0.1f);
        project(w->ne[1], x->ne[1], weights.data(), a, output.data());
        ggml_backend_tensor_set(t, output.data(), 0, 4*output.size());
        ++replacements;
        std::printf("W\t%s\n", name.c_str());
    }
};

static void check_oracle() {
    constexpr int k = 768;
    std::vector<float> w(k), x(k), dw(k);
    for (int i=0; i<k; ++i) {
        w[i] = std::sin(0.072*i)+0.15f;
        x[i] = std::cos(0.093*i);
    }
    const auto *tw = ggml_get_type_traits(GGML_TYPE_Q4_K);
    std::vector<unsigned char> packed(ggml_row_size(GGML_TYPE_Q4_K, k));
    tw->from_float_ref(w.data(), packed.data(), k);
    tw->to_float(packed.data(), dw.data(), k);
    auto a = cpu_pack(1, x.data());
    float ref = 0;
    for (int i=0; i<k; ++i) ref += dw[i]*a.values[i];
    float out = 0;
    project(1, 1, packed.data(), a, &out);
    assert(std::abs(ref-out) < 1e-4);
    // The independently rounded DS4 sum must affect the min contribution.
    std::vector<float> offsets(k);
    std::fill_n(packed.data()+16, 128, 0);
    tw->to_float(packed.data(), offsets.data(), k);
    project(1, 1, packed.data(), a, &out);
    a.sums[0] += 0.5f;
    float changed = 0;
    project(1, 1, packed.data(), a, &changed);
    assert(std::abs((changed-out)-0.5f*offsets[0]) < 1e-4);

}
"""

MAIN = r"""
int main(int argc, char **argv) {
    if (argc == 1) {
        check_oracle();
        for (const char *name : {"cudaMalloc", "cudaFree", "cudaMemcpy", "cudaDeviceSynchronize",
                                 "_Z22quantize_mmq_q8_1_cudaPKv9ggml_typePKiPvS1_llllllllP11CUstream_st"})
            symbol<void (*)()>(name);
        return 0;
    }
    if (argc != 2) return 2;
    int n, expected, cpu_expected;
    if (!(std::cin >> n >> expected >> cpu_expected) || (n != 22 && n != 23)) return 3;
    if (expected < 0 || expected >= vocab || cpu_expected < 0 || cpu_expected >= vocab) return 3;
    IDs prompt(n), past;
    for (auto &id : prompt)
        if (!(std::cin >> id) || id < 0 || id >= vocab) return 4;
    llama_backend_init();
    for (int mode : {0, 1, 2}) {
        Oracle oracle{mode};
        Model model(argv[1], &oracle, Trace::collect);
        std::printf("P\t%d\t0\n", mode);
        const float *p = model.step(prompt, past);
        const int first = top(p);
        const int64_t ne[4] = {vocab, 1, 1, 1};
        const size_t nb[4] = {4, 4*vocab, 4*vocab, 4*vocab};
        Trace::tensor("logits", reinterpret_cast<const unsigned char *>(p), ne, nb);
        int second = first == 0 ? 1 : 0;
        for (int i=0; i<vocab; ++i)
            if (i != first && p[i] > p[second]) second = i;
        std::printf("D\t%d\t%d\t%.9g\t%.9g\t%.9g\t%.9g\n",
                    first, second, p[first], p[second], p[expected], p[cpu_expected]);
        if ((!mode && first != expected) || (mode && !oracle.replacements)) return 5;
    }
    llama_backend_free();
}
"""


def run_replay(arm, cpp, revision, cpu_pin, gpu_pin, cpu):
    import contextlib
    import io

    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if subprocess.check_output(["git", "-C", Path.home() / "llama.cpp", "rev-parse", "HEAD"],
                               text=True).strip() != revision:
        raise ValueError("Different reader")
    if args.self_test:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        assert execute(cpp, [], "", 1) == ""
        return
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 6):
        raise ValueError("Expected one allocated SM86 GPU")
    path = Path(f"/mnt/d/t64/v8-{arm}-arc32-20261228/arc.json")
    if pin(path) != gpu_pin:
        raise ValueError("Different saved CUDA trace")
    device = saved_rows(json.loads(path.read_bytes()))
    i = 14 if arm == "native" else 15
    key, prompt, original, *_ = cpu[i]
    other, p, gpu, *_ = device[i]
    if key != other or prompt != p or original[0] == gpu[0]:
        raise ValueError("Different saved replay")
    wire = " ".join(map(str, (len(prompt), gpu[0], original[0], *prompt))) + "\n"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if arm == "native":
            native(cpp, wire)
        else:
            score(cpp, wire, revision)
    rows = []
    for line in buf.getvalue().splitlines():
        tag, key_or_id, *fields = line.split("\t")
        if tag == "P":
            row = dict(intervention=("stock", "q8_k", "q8_1")[int(key_or_id)], tensors={}, routes={}, replaced=[])
            rows.append(row)
        elif tag == "W":
            row["replaced"].append(key_or_id)
        elif tag == "T":
            row["tensors"][key_or_id] = fields
        elif tag == "R":
            row["routes"][key_or_id] = fields
        elif tag == "D":
            row["top_id"] = int(key_or_id)
            row["runner_id"] = int(fields[0])
            (row["top_logit"], row["runner_logit"],
             row["saved_cuda_token_logit"], row["saved_cpu_token_logit"]) = map(float, fields[1:])
            row["margin"] = row["top_logit"] - row["runner_logit"]
        else:
            raise ValueError(f"Unexpected trace row {tag}")
    if (len(rows) != 3 or rows[0]["replaced"] or not rows[1]["replaced"]
            or rows[1]["replaced"] != rows[2]["replaced"]):
        raise ValueError("Incomplete ablation")
    if not all(len(row["routes"]) == 12 for row in rows):
        raise ValueError("Missing ordered routes")
    for row in rows:
        row["route_order_flips_vs_stock"] = sum(
            u != v for k, values in row["routes"].items()
            for u, v in zip(values, rows[0]["routes"][k], strict=True))
        row["route_set_flips_vs_stock"] = sum(
            set(u.split(",")) != set(v.split(",")) for k, values in row["routes"].items()
            for u, v in zip(values, rows[0]["routes"][k], strict=True))
    result = dict(arm=arm, case=key, prompt_ids=prompt, cpu_pin=cpu_pin, gpu_pin=gpu_pin,
                  engine=revision, saved_cpu_id=original[0], saved_cuda_id=gpu[0], rows=rows)
    if args.output:
        with args.output.open("x") as f:
            json.dump(result, f)
    else:
        print(json.dumps(result))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("native", "tied"))
    args = cli.parse_args()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        emit(args.arm, "cuda")
    prefix, call = buf.getvalue().rsplit("\nrun(", 1)
    bind = list(ast.literal_eval("(" + call.strip()[:-1] + ")"))
    bind.pop(1)
    cpp = bind[1].split("static const char *stop_at(", 1)[0]
    cpp = cpp.replace("struct Trace {", ORACLE + "\nstruct Trace {", 1)
    cpp = cpp.replace("bool ask, void *)", "bool ask, void *opaque)", 1)
    cpp = cpp.replace("if (ask) return true;\n        std::vector<unsigned char> bytes",
                      "if (ask) return true;\n        static_cast<Oracle *>(opaque)->replace(t, name);\n"
                      "        std::vector<unsigned char> bytes", 1)
    bind[1] = cpp + MAIN
    code = prefix + "\n" + inspect.getsource(run_replay) + f"\nrun_replay{tuple(bind)!r}\n"
    compile(code, "v8-q8k-replay", "exec")
    print(code)


if __name__ == "__main__":
    main()
