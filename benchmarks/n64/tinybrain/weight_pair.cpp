// CPU only. Compare two GGUF weight files on the same llama.cpp build.
#include "llama.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using IDs = std::vector<llama_token>;
constexpr int cap = 128, vocab = 32000;
static bool stop(int id) { return id == 7 || id == 1; }

struct Model {
    llama_model *model;
    llama_context *ctx;
    const llama_vocab *dictionary;
    explicit Model(const char *file) {
        auto m = llama_model_default_params();
        m.n_gpu_layers = 0;
        model = llama_model_load_from_file(file, m);
        assert(model);
        dictionary = llama_model_get_vocab(model);
        assert(llama_vocab_n_tokens(dictionary) == vocab);
        auto p = llama_context_default_params();
        p.n_ctx = p.n_batch = p.n_ubatch = cap;
        p.n_seq_max = 1;
        p.type_k = p.type_v = GGML_TYPE_F16;
        p.n_threads = p.n_threads_batch = 4;
        p.offload_kqv = false;
        ctx = llama_init_from_model(model, p);
        assert(ctx);
    }
    ~Model() { llama_free(ctx); llama_model_free(model); }
    const float *step(IDs &prompt, IDs &past) {
        if (past.empty()) llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = past.empty() ? llama_batch_get_one(prompt.data(), int(prompt.size()))
                                  : llama_batch_get_one(&past.back(), 1);
        if (llama_decode(ctx, batch) != 0) std::abort();
        auto logits = llama_get_logits_ith(ctx, -1);
        if (!logits) std::abort();
        return logits;
    }
    std::string piece(int token) const {
        char bytes[256];
        int n = llama_token_to_piece(dictionary, token, bytes, sizeof(bytes), 0, true);
        assert(n >= 0 && n <= int(sizeof(bytes)));
        return std::string(bytes, n);
    }
    void render(const IDs &ids) const {
        for (auto id : ids) if (!stop(id))
            for (unsigned char ch : piece(id)) std::printf("%02x", unsigned(ch));
    }
};

static int top(const float *x) { return int(std::max_element(x, x+vocab)-x); }
static double kl(const float *p, const float *q, int a, int b) {
    double u = 0, v = 0, t = 0;
    for (int i=0; i<vocab; ++i) {
        const double l = double(p[i])-p[a], r = double(q[i])-q[b];
        const double w = std::exp(l);
        u += w;
        v += std::exp(r);
        t += w*(l-r);
    }
    const double d = t/u + std::log(v/u);
    if (!std::isfinite(d) || d < -1e-9) std::abort();
    return std::max(d, 0.0);
}
static void emit_ids(const IDs &ids) {
    for (size_t i=0; i<ids.size(); ++i) std::printf("%s%d", i?",":"", ids[i]);
    std::putchar('\t');
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    {
        Model ref(argv[1]), alt(argv[2]);
        for (int id=0; id<vocab; ++id)
            if (ref.piece(id) != alt.piece(id)) return 3;
        int n;
        std::string name;
        while (std::cin >> name >> n) {
            if (n < 1 || n >= cap) return 4;
            IDs prompt(n), gold, forced, free_ids;
            for (auto &id : prompt)
                if (!(std::cin >> id) || id < 0 || id >= vocab) return 5;
            double sum=0, worst=0;
            while (int(gold.size()) + n < cap) {
                const float *p = ref.step(prompt,gold);
                const float *q = alt.step(prompt,gold);
                const int a=top(p), b=top(q);
                const double d=kl(p,q,a,b);
                sum+=d;
                worst=std::max(worst,d);
                gold.push_back(a);
                forced.push_back(b);
                if (stop(a)) break;
            }
            if (forced == gold) free_ids = gold;
            else {
                while (int(free_ids.size()) + n < cap) {
                    free_ids.push_back(top(alt.step(prompt,free_ids)));
                    if (stop(free_ids.back())) break;
                }
            }
            std::printf("%s\t%.12g\t%.12g\t",name.c_str(),sum,worst);
            emit_ids(gold); emit_ids(forced); emit_ids(free_ids);
            ref.render(gold); std::putchar('\t'); alt.render(free_ids);
            std::putchar('\n');
            std::fflush(stdout);
        }
    }
    llama_backend_free();
}
// tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.21
