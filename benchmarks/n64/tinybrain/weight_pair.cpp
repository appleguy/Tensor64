// CPU only. Compare two GGUF weight files on the same llama.cpp build.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using IDs = std::vector<llama_token>;
constexpr int cap = 128, vocab = 32000;
static bool stop(int id) { return id == 7 || id == 1; }

// Preserve token, layer, rank order even when top-k is a strided view of argsort.
struct Routes {
    std::vector<int32_t> ids;
    void begin(int n) { ids.assign(n*12*4, -1); }
    static bool collect(ggml_tensor *t, bool ask, void *opaque) {
        int layer = -1;
        if (std::sscanf(t->name, "ffn_moe_topk-%d", &layer) != 1 &&
            std::sscanf(t->name, "ffn_moe_argsort-%d", &layer) != 1) return false;
        if (ask) return true;
        auto &ids = static_cast<Routes *>(opaque)->ids;
        assert(t->type == GGML_TYPE_I32 && layer >= 0 && layer < 12);
        assert(t->ne[0] >= 4 && t->nb[0] == sizeof(int32_t) && size_t(t->ne[1])*48 == ids.size());
        for (int j=0; j<t->ne[1]; ++j) {
            int32_t keys[4];
            ggml_backend_tensor_get(t, keys, j*t->nb[1], sizeof(keys));
            for (int k=0; k<4; ++k) {
                auto &v = ids[j*48+layer*4+k];
                assert(keys[k] >= 0 && keys[k] < 24 && (v == -1 || v == keys[k]));
                v = keys[k];
            }
        }
        return true;
    }
};

struct Model {
    llama_model *model;
    llama_context *ctx;
    const llama_vocab *dictionary;
    Routes *routes;
    explicit Model(const char *file, Routes *capture=nullptr,
                   ggml_backend_sched_eval_callback observe=Routes::collect) : routes(capture) {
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
        if (routes) {
            p.cb_eval = observe;
            p.cb_eval_user_data = routes;
        }
        ctx = llama_init_from_model(model, p);
        assert(ctx);
    }
    ~Model() { llama_free(ctx); llama_model_free(model); }
    const float *step(IDs &prompt, IDs &past) {
        if (past.empty()) llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = past.empty() ? llama_batch_get_one(prompt.data(), int(prompt.size()))
                                  : llama_batch_get_one(&past.back(), 1);
        int8_t all[cap];
        if (routes) {
            // Without every output the final layer can omit all but the last prompt row.
            routes->begin(batch.n_tokens);
            std::fill_n(all, batch.n_tokens, int8_t(1));
            batch.logits = all;
        }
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
static inline std::string chat_prompt(const std::string &question) {
    return " <|user|>\n"+question+"\n<|end|>\n<|assistant|>\n";
}
#ifndef T64_WEIGHT_MODEL_ONLY
static int trace(const char *path, int bits, const std::string &inputs) {
    std::istringstream data(inputs);
    Routes captured;
    Model model(path, &captured);
    std::string name;
    int n, m;
    while (data >> name >> n >> m) {
        if (n < 1 || m < 1 || n+m > cap) return 4;
        IDs prompt(n), reference(m);
        for (auto *seq : {&prompt, &reference})
            for (auto &id : *seq) if (!(data >> id) || id < 0 || id >= vocab) return 5;
        for (bool matched : {true,false}) {
            IDs past;
            const int limit = matched ? m : cap-n;
            for (int i=0; i<limit; ++i) {
                const int in = i ? past.back() : prompt.back();
                const int prediction = top(model.step(prompt, past));
                std::printf("STEP\t%s\t%d\t%s\t%d\t%d\t%d\t",name.c_str(),bits,
                            matched ? "matched" : "free",i,in,prediction);
                for (size_t j=0; j<captured.ids.size(); ++j) {
                    if (captured.ids[j] < 0) {
                        std::fprintf(stderr,"missing router at layer %zu\n",j%48/4);
                        return 6;
                    }
                    std::printf("%s%d",j ? "," : "",captured.ids[j]);
                }
                std::putchar('\n');
                past.push_back(matched ? reference[i] : prediction);
                if (stop(past.back())) break;
            }
        }
    }
    return 0;
}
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
// All arms see the very same Q8 trajectory before each gets its own free reply.
static int sweep(int count, char **paths, const char *prefill = "") {
    std::vector<std::unique_ptr<Model>> models;
    for (int i=0; i<count; ++i) {
        models.emplace_back(new Model(paths[i]));
        if (i) for (int id=0; id<vocab; ++id)
            if (models[0]->piece(id) != models[i]->piece(id)) return 3;
    }
    std::string name, question;
    while (std::getline(std::cin, name, '\t') && std::getline(std::cin, question)) {
        // A supplied assistant prefix consumes prompt space, never generated IDs.
        auto text=chat_prompt(question)+prefill;
        IDs prompt(cap);
        for (auto &m:models) {
            IDs ids(cap);
            const int n=llama_tokenize(m->dictionary,text.data(),text.size(),ids.data(),cap,false,true);
            if (n<1 || n>=cap) return 4;
            ids.resize(n);
            if (m==models.front()) prompt=ids;
            else if (ids!=prompt) return 5;
        }
        IDs past;
        std::vector<IDs> forced(count);
        std::vector<double> divergence(count);
        while (past.size()+prompt.size()<cap) {
            const float *p=models.front()->step(prompt,past);
            int a=top(p);
            forced[0].push_back(a);
            for (int i=1;i<count;++i) {
                const float *q=models[i]->step(prompt,past);
                int b=top(q);
                forced[i].push_back(b);
                divergence[i]+=kl(p,q,a,b);
            }
            past.push_back(a);
            if (stop(a)) break;
        }
        std::printf("%s\t",name.c_str());
        emit_ids(prompt);
        for (int i=0;i<count;++i) {
            IDs reply;
            if (forced[i]==past) reply=past;
            else while (prompt.size()+reply.size()<cap) {
                reply.push_back(top(models[i]->step(prompt,reply)));
                if (stop(reply.back())) break;
            }
            std::printf("%.12g\t",divergence[i]);
            emit_ids(forced[i]); emit_ids(reply);
            models[i]->render(reply);
            std::putchar(i==count-1?'\n':'\t');
        }
        std::fflush(stdout);
    }
    return 0;
}
int main(int argc, char **argv) {
    if (argc==4 && std::strcmp(argv[1],"--mixed-prefill")==0) {
        llama_backend_init();
        int result=sweep(1,argv+3,argv[2]);
        llama_backend_free();
        return result;
    }
    if (argc==4 && std::strcmp(argv[1],"--routes")==0) {
        llama_backend_init();
        std::ostringstream data;
        data << std::cin.rdbuf();
        int result=trace(argv[2],8,data.str());
        if (!result) result=trace(argv[3],4,data.str());
        llama_backend_free();
        return result;
    }
    if (argc>=4 && std::strcmp(argv[1],"--sweep")==0) {
        llama_backend_init();
        int result=sweep(argc-2,argv+2);
        llama_backend_free();
        return result;
    }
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
#endif
// tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.21
