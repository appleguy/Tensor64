"""Separate layer-0 Q activation packing from the dot kernel on frozen V8 inputs."""
import argparse
import ast
import contextlib
import inspect
import io

from v8_arc_trace import emit

CPP = r"""
#include "ggml-alloc.h"

struct Projection {
    std::vector<float> x, cpu;
    std::vector<unsigned char> w;
    int rows = 0;

    static bool capture(ggml_tensor *t, bool ask, void *opaque) {
        if (std::strcmp(t->name, "Qcur-0") || t->op != GGML_OP_MUL_MAT) return false;
        if (ask) return true;
        auto &p = *static_cast<Projection *>(opaque);
        const auto *weight = t->src[0];
        const auto *input = t->src[1];
        assert(weight->type == GGML_TYPE_Q4_K && weight->ne[0] == 768 && weight->ne[1] == 768);
        assert(input->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32);
        assert(input->ne[0] == 768 && t->ne[0] == 768 && input->ne[1] == t->ne[1]);
        assert(p.rows == 0 && ggml_is_contiguous(weight) && ggml_is_contiguous(input) && ggml_is_contiguous(t));
        p.rows = t->ne[1];
        p.x.resize(768*p.rows);
        p.cpu.resize(768*p.rows);
        ggml_backend_tensor_get(input, p.x.data(), 0, 4*p.x.size());
        ggml_backend_tensor_get(t, p.cpu.data(), 0, 4*p.cpu.size());
        return true;
    }

    std::vector<float> fixed_dot(bool device) const {
        auto backend = ggml_backend_init_by_type(
            device ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        assert(backend);
        auto ctx = ggml_init({ggml_graph_overhead() + 4*ggml_tensor_overhead(), nullptr, true});
        auto a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 768, 768);
        auto b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 768, rows);
        auto out = ggml_mul_mat(ctx, a, b);
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buffer);
        ggml_backend_tensor_set(a, w.data(), 0, w.size());
        ggml_backend_tensor_set(b, x.data(), 0, 4*x.size());
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> y(cpu.size());
        ggml_backend_tensor_get(out, y.data(), 0, 4*y.size());
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return y;
    }
};

template<class T>
static void dump(const std::vector<T> &data) {
    auto ptr = reinterpret_cast<const char *>(data.data());
    hex(std::string(ptr, data.size()*sizeof(T)));
    std::putchar('\n');
}

int main(int argc, char **argv) {
    if (argc == 1) return 0;
    if (argc != 2) return 2;
    int n, decision, device;
    if (!(std::cin >> n >> decision >> device) || n < 22 || n > 23) return 3;
    IDs prompt(n), past;
    for (auto &id : prompt)
        if (!(std::cin >> id) || id < 0 || id >= vocab) return 4;
    llama_backend_init();
    Projection p;
    {
        Model model(argv[1], &p, Projection::capture);
        if (top(model.step(prompt, past)) != decision || p.rows != n) return 5;
    }
    dump(p.x);
    dump(p.cpu);
    std::string raw;
    if (!(std::cin >> raw) || raw.size() != 2*768*3*144) return 6;
    auto weights = unhex(raw);
    p.w.assign(weights.begin(), weights.end());
    dump(p.fixed_dot(device));

    llama_backend_free();
}
"""


def projector(w, q4):
    import numpy as np

    blocks = w.reshape(-1, 144)
    scales, minima = q4.get_scale_min(blocks[:, 4:16])
    d = (blocks[:, :2].copy().view("<f2").astype("d") * scales).reshape(768, 24)
    m = (blocks[:, 2:4].copy().view("<f2").astype("d") * minima).reshape(768, 24)
    shifts = np.array([0, 4], dtype="u1").reshape(1, 1, 2, 1)
    codes = ((blocks[:, 16:].reshape(-1, 4, 1, 32) >> shifts) & 15).reshape(768, 24, 32)
    return (d[..., None] * codes).reshape(768, 768), m


def exact(x, wd, m, sums=None):
    if sums is None:
        sums = x.reshape(-1, 24, 32).sum(axis=-1)
    return x @ wd.T - sums @ m.T


def summary(y):
    import numpy as np
    assert np.isfinite(y).all()
    return dict(rms=float(np.sqrt(np.mean(y*y))), max_abs=float(np.max(np.abs(y))))


def run_projection(arm, cpp, revision, reference, gpu_pin, cpu):
    import ctypes as ct
    import numpy as np

    cli = argparse.ArgumentParser()
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.cuda:
        import torch
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 6):
            raise ValueError("Expected one allocated SM86 GPU")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    llama = Path.home() / "llama.cpp"
    if subprocess.check_output(["git", "-C", llama, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError("Different reader")
    case, expected_len = (14, 22) if arm == "native" else (15, 23)
    key, prompt, generated, _ = cpu[case]
    if len(prompt) != expected_len:
        raise ValueError("Different prefill size")
    sys.path.insert(0, str(llama / "gguf-py"))
    from gguf import GGUFReader, GGMLQuantizationType
    from gguf.quants import Q4_K

    path = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    if pin(path) != Q4:
        raise ValueError("Projection weight pin changed")
    weights, = (t for t in GGUFReader(str(path)).tensors if t.name == "blk.0.attn_q.weight")
    if weights.tensor_type != GGMLQuantizationType.Q4_K or tuple(weights.shape) != (768, 768):
        raise ValueError("Different projection geometry")
    w = weights.data.ravel()
    buf = io.StringIO()
    wire = " ".join(map(str, (len(prompt), generated[0], int(args.cuda), *prompt))) + "\n"
    wire = wire.rstrip() + " " + w.tobytes().hex() + "\n"
    with contextlib.redirect_stdout(buf):
        if arm == "native":
            native(cpp, wire)
        else:
            score(cpp, wire, revision)
    raw = [bytes.fromhex(row) for row in buf.getvalue().splitlines()]
    x, y = (np.frombuffer(b, "<f4").reshape(-1, 768) for b in raw[:2])
    wd, m = projector(w, Q4_K)
    ideal = exact(x.astype("d"), wd, m)
    libs = llama / "build/bin"
    ct.CDLL(str(libs / "libggml-base.so"), mode=ct.RTLD_GLOBAL)
    cpu_lib = ct.CDLL(str(libs / "libggml-cpu.so"))
    pack_cpu = cpu_lib.quantize_row_q8_K
    pack_cpu.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
    pack_cpu.restype = None
    q8k = np.dtype([("d", "<f4"), ("q", "i1", 256), ("bsums", "<i2", 16)])
    packed_cpu = np.empty((len(x), 3), dtype=q8k)
    pack_cpu(x.ctypes.data, packed_cpu.ctypes.data, x.size)
    x_cpu = (packed_cpu["d"][..., None].astype("d") * packed_cpu["q"]).reshape(-1, 768)
    cpu_reference = exact(x_cpu, wd, m)
    stats = dict(cpu_pack_minus_fp64=summary(cpu_reference-ideal),
                 cpu_dot_residual=summary(y-cpu_reference))
    if stats["cpu_dot_residual"]["max_abs"] > 2e-5:
        raise ValueError("CPU fixed-input reference does not reproduce the dot")

    fixed = np.frombuffer(raw[2], "<f4").reshape(len(x), 768).astype("d")
    if args.cuda:
        device = "cuda:0"
        gx = torch.from_numpy(x.copy()).to(device).contiguous()
        rows = len(x)
        padded = 1024
        dest = torch.empty((padded//128, rows, 144), dtype=torch.uint8, device=device)
        library = ct.CDLL(str(libs / "libggml-cuda.so"))
        pack_gpu = getattr(library, "_Z22quantize_mmq_q8_1_cudaPKv9ggml_typePKiPvS1_llllllllP11CUstream_st")
        pack_gpu.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int,
                             *([ct.c_int64]*8), ct.c_void_p]
        pack_gpu.restype = None
        # GGML F32 and Q4_K enum IDs. DS4 planes are indexed by unit, then prompt row.
        pack_gpu(gx.data_ptr(), 0, None, dest.data_ptr(), 12, 768, 768, rows*768,
                 rows*768, padded, rows, 1, 1, torch.cuda.current_stream().cuda_stream)
        packed = dest.cpu().numpy()[:6].transpose(1, 0, 2).copy()
        ds = packed[..., :16].copy().view("<f2").astype("d").reshape(rows, 24, 2)
        codes = packed[..., 16:].view("i1").reshape(rows, 24, 32)
        x_gpu = (ds[..., 0, None] * codes).reshape(rows, 768)
        if summary(x_gpu-x)["max_abs"] > 0.1 or not np.any(codes):
            raise ValueError("Unexpected CUDA activation packing layout")
        gpu_reference = exact(x_gpu, wd, m, ds[..., 1])
        gpu = fixed
        stats.update(gpu_pack_minus_fp64=summary(gpu_reference-ideal),
                     pack_delta=summary(gpu_reference-cpu_reference),
                     gpu_dot_residual=summary(gpu-gpu_reference),
                     kernel_residual_delta=summary((gpu-gpu_reference)-(y-cpu_reference)),
                     fixed_input_device_delta=summary(gpu-y))
    else:
        stats["isolated_cpu_minus_full_cpu"] = summary(fixed-y)
        if stats["isolated_cpu_minus_full_cpu"]["max_abs"] > 2e-5:
            raise ValueError("Isolated CPU projection disagrees with captured CPU projection")
    norm_hash = 14695981039346656037
    for bits in x.view("<u4").ravel():
        norm_hash = ((norm_hash ^ int(bits))*1099511628211) & ((1 << 64)-1)
    result = dict(norm_fingerprint=f"{norm_hash:016x}", arm=arm, case=key, rows=len(x), engine=revision, cpu_pin=reference,
                  gpu_control_pin=gpu_pin, stats=stats)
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
        emit(args.arm, "cpu")
    code = buf.getvalue()
    # Override only the CPU visibility mask to allow the isolated projection
    # on allocation. The full model's offload flags remain CPU.
    code = code.replace('CUDA_VISIBLE_DEVICES="",', '')
    prefix, call = code.rsplit("\nrun(", 1)
    args = list(ast.literal_eval("(" + call.strip()[:-1] + ")"))
    args.pop(1)  # backend
    args[1] = args[1].split("static std::string stage(", 1)[0] + CPP
    code = "import contextlib,io\n" + prefix + "\n" + "\n".join(map(inspect.getsource, (projector, exact, summary, run_projection)))
    code += f"\nrun_projection{tuple(args)!r}\n"
    compile(code, "v8-q-projection", "exec")
    print(code)


if __name__ == "__main__":
    main()
