// CPU-only greedy reference runner using the official llama.cpp library.
// Usage: greedy_ref MODEL_GGUF STOP_ID[,STOP_ID...] < prompts.tsv > steps.tsv
// Input lines:  <id>\t<hex-encoded UTF-8 prompt text>
// Output lines: PROMPT\t<id>\t<n_tokens>\t<comma-separated prompt ids>
//               STEP\t<id>\t<step>\t<token>\t<top1_id>\t<top1_logit>\t<top2_id>\t<top2_logit>\t<gap_logit>\t<prob1>\t<prob2>\t<gap_prob>\t<is_stop>
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Model {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;

    explicit Model(const char *path, int threads) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(path, mp);
        if (!model) { std::fprintf(stderr, "failed to load model\n"); std::exit(2); }
        vocab = llama_model_get_vocab(model);
        auto cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = 128;
        cp.n_seq_max = 1;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.offload_kqv = false;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) { std::fprintf(stderr, "failed to create context\n"); std::exit(3); }
    }
    ~Model() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
    const float *decode(const llama_token *tokens, int n) {
        auto batch = llama_batch_get_one(const_cast<llama_token *>(tokens), n);
        if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "llama_decode failed\n"); std::exit(4); }
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) { std::fprintf(stderr, "missing logits\n"); std::exit(5); }
        return logits;
    }
};

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static std::string decode_hex(const std::string &hex) {
    if (hex.size() % 2) { std::fprintf(stderr, "odd hex length\n"); std::exit(6); }
    std::string out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        int a = hexval(hex[i]), b = hexval(hex[i + 1]);
        if (a < 0 || b < 0) { std::fprintf(stderr, "bad hex\n"); std::exit(7); }
        out.push_back(char((a << 4) | b));
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL STOP_IDS [THREADS] [STEPS]\n", argv[0]);
        return 1;
    }
    std::vector<int> stops;
    {
        std::stringstream ss(argv[2]);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) stops.push_back(std::atoi(item.c_str()));
    }
    int threads = argc > 3 ? std::atoi(argv[3]) : 4;
    int steps = argc > 4 ? std::atoi(argv[4]) : 10;
    if (steps < 1) return 1;

    Model m(argv[1], threads);
    const int vocab = llama_vocab_n_tokens(m.vocab);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        auto tab = line.find('\t');
        if (tab == std::string::npos) { std::fprintf(stderr, "bad input line\n"); return 2; }
        std::string id = line.substr(0, tab);
        std::string text = decode_hex(line.substr(tab + 1));

        std::vector<llama_token> prompt(text.size() + 64);
        int n = llama_tokenize(m.vocab, text.data(), (int)text.size(), prompt.data(), (int)prompt.size(), false, true);
        if (n < 1) { std::fprintf(stderr, "tokenize failed for %s: %d\n", id.c_str(), n); return 3; }
        prompt.resize(n);
        if (n + steps > 128) { std::fprintf(stderr, "prompt too long for context\n"); return 4; }

        std::printf("PROMPT\t%s\t%d\t", id.c_str(), n);
        for (int i = 0; i < n; ++i) std::printf("%s%d", i ? "," : "", prompt[i]);
        std::putchar('\n');

        llama_memory_clear(llama_get_memory(m.ctx), true);
        const float *logits = m.decode(prompt.data(), n);
        std::vector<llama_token> generated;
        generated.reserve(steps);
        for (int step = 0; step < steps; ++step) {
            int top1_id = 0, top2_id = 0;
            float top1 = -INFINITY, top2 = -INFINITY;
            for (int i = 0; i < vocab; ++i) {
                float v = logits[i];
                if (v > top1) {
                    top2 = top1; top2_id = top1_id;
                    top1 = v; top1_id = i;
                } else if (v > top2) {
                    top2 = v; top2_id = i;
                }
            }
            double sum = 0.0;
            for (int i = 0; i < vocab; ++i) sum += std::exp(double(logits[i]) - double(top1));
            double p1 = 1.0 / sum;
            double p2 = std::exp(double(top2) - double(top1)) / sum;
            double gap_logit = double(top1) - double(top2);
            double gap_prob = p1 - p2;
            bool is_stop = false;
            for (int s : stops) if (top1_id == s) is_stop = true;
            std::printf(
                "STEP\t%s\t%d\t%d\t%d\t%.9g\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%d\n",
                id.c_str(), step, top1_id, top1_id, double(top1), top2_id, double(top2),
                gap_logit, p1, p2, gap_prob, is_stop ? 1 : 0);
            generated.push_back(top1_id);
            if (step + 1 < steps) {
                logits = m.decode(&generated.back(), 1);
            }
        }
    }
    return 0;
}
