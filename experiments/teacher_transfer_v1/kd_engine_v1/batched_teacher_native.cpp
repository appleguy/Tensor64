// Teacher-forced full-vocabulary heads. Input: T64RQ002 requests; output: JSONL.
#include "../lightning30b_package/src/cache_format.hpp"
#include "../lightning30b_package/src/backend_init.hpp"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static void head(const float * logits, size_t n, int gold) {
    if (n < 128 || gold < 0 || size_t(gold) >= n) throw std::runtime_error("invalid vocabulary or target");
    double mx = -INFINITY;
    for (size_t i=0; i<n; ++i) {
        if (std::isnan(logits[i]) || logits[i] == INFINITY) throw std::runtime_error("invalid logit");
        mx=std::max(mx,double(logits[i]));
    }
    if (!std::isfinite(mx)) throw std::runtime_error("no finite logits");
    double sum=0; for (size_t i=0; i<n; ++i) sum+=std::exp(double(logits[i])-mx);
    const double logz=mx+std::log(sum);
    std::vector<int> ids(n); std::iota(ids.begin(),ids.end(),0);
    std::partial_sort(ids.begin(),ids.begin()+128,ids.end(),[&](int a,int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    double mass=0; for(int i=0; i<128; ++i) mass+=std::exp(double(logits[ids[i]])-logz);
    std::cout << "\"logZ\":" << logz << ",\"observed_logp\":" << double(logits[gold])-logz
              << ",\"captured_mass\":" << mass << ",\"other_mass\":" << std::max(0.0,1.0-mass) << ",\"top128\":[";
    for(int i=0; i<128; ++i) { int id=ids[i]; if(i) std::cout << ',';
        std::cout << "{\"id\":" << id << ",\"logit\":" << logits[id] << ",\"logprob\":" << double(logits[id])-logz << '}'; }
    std::cout << ']';
}
int main(int argc,char **argv) try {
    std::cout << std::setprecision(12);
    if (argc==2 && std::string(argv[1])=="--math-test") {
        std::vector<float> l(256,0); l[0]=2; std::cout << '{'; head(l.data(),l.size(),0); std::cout << "}\n"; return 0;
    }
    const bool cpu = argc==5 && std::string(argv[4])=="--cpu";
    if(argc!=4 && !cpu) throw std::runtime_error("usage: batched_teacher_native MODEL REQUESTS THREADS [--cpu]");
    const auto requests=t64::read_requests(argv[2]); size_t max_prompt=0,max_rows=0;
    for(const auto &r:requests) { max_prompt=std::max(max_prompt,r.prompt_ids.size()); max_rows=std::max(max_rows,r.rows.size()); }
    t64::backend_init(); auto mp=llama_model_default_params(); mp.n_gpu_layers=cpu ? 0 : 99;
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("CUDA0"), nullptr};
    if (!cpu) {
        if (!devices[0]) throw std::runtime_error("visible CUDA0 device unavailable");
        mp.devices=devices;
    } else {
        mp.devices=nullptr;
    }
    llama_model *model=llama_model_load_from_file(argv[1],mp); if(!model) throw std::runtime_error("model load failed");
    size_t nv=llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp=llama_context_default_params(); cp.n_ctx=uint32_t(max_prompt); cp.n_batch=uint32_t(max_prompt);
    cp.n_ubatch=uint32_t(max_prompt); cp.n_outputs_max=uint32_t(max_rows); cp.n_threads=std::stoi(argv[3]);
    cp.n_threads_batch=cp.n_threads; cp.n_seq_max=1; cp.kv_unified=true;
    auto *ctx=llama_init_from_model(model,cp); if(!ctx) throw std::runtime_error("context creation failed");
    auto batch=llama_batch_init(int32_t(max_prompt),0,1);
    for(size_t wi=0; wi<requests.size(); ++wi) {
        const auto &r=requests[wi]; llama_memory_clear(llama_get_memory(ctx),true); batch.n_tokens=int32_t(r.prompt_ids.size()); size_t row=0;
        for(size_t p=0;p<r.prompt_ids.size();++p) {
            batch.token[p]=r.prompt_ids[p]; batch.pos[p]=int32_t(p); batch.n_seq_id[p]=1; batch.seq_id[p][0]=0;
            batch.logits[p]=(row<r.rows.size() && r.rows[row].prompt_position==p); if(batch.logits[p]) ++row;
        }
        auto start=std::chrono::steady_clock::now();
        if(row!=r.rows.size() || llama_decode(ctx,batch)!=0) throw std::runtime_error("decode failed");
        llama_synchronize(ctx);
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        for(const auto &q:r.rows) {
            const float *logits=llama_get_logits_ith(ctx,int32_t(q.prompt_position)); if(!logits) throw std::runtime_error("missing logits");
            std::cout << "{\"window\":" << wi << ",\"position\":" << q.student_position << ",\"token_id\":" << q.gold_teacher_id << ",\"decode_seconds\":" << seconds << ',';
            head(logits,nv,q.gold_teacher_id); std::cout << "}\n";
        }
    }
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
} catch(const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
