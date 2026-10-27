#include "cache_format.hpp"
#include "cache_math.hpp"
#include "backend_init.hpp"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc,char ** argv) try {
    if(argc!=5) { std::cerr<<"usage: teacher_nll_reference MODEL.gguf REQUESTS.bin THREADS GPU_LAYERS\n"; return 2; }
    const auto reqs=t64::read_requests(argv[2]); const int threads=std::stoi(argv[3]), ngl=std::stoi(argv[4]);
    size_t max_prompt=0; uint32_t max_rows=0;
    for(const auto & r:reqs) { max_prompt=std::max(max_prompt,r.prompt_ids.size()); max_rows=std::max<uint32_t>(max_rows,r.rows.size()); }
    t64::backend_init(); auto mp=llama_model_default_params(); mp.n_gpu_layers=ngl;
    llama_model * model=llama_model_load_from_file(argv[1],mp); if(!model) throw std::runtime_error("model load failed");
    const size_t nv=llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp=llama_context_default_params(); cp.n_ctx=uint32_t(max_prompt); cp.n_batch=uint32_t(max_prompt);
    cp.n_ubatch=uint32_t(std::min<size_t>(max_prompt,512)); cp.n_outputs_max=max_rows; cp.n_threads=threads;
    cp.n_threads_batch=threads; cp.n_seq_max=1; cp.kv_unified=true;
    llama_context * ctx=llama_init_from_model(model,cp); if(!ctx) throw std::runtime_error("context creation failed");
    llama_batch batch=llama_batch_init(int32_t(max_prompt),0,1); std::cout<<std::setprecision(12);
    for(const auto & req:reqs) {
        llama_memory_clear(llama_get_memory(ctx),true); batch.n_tokens=int32_t(req.prompt_ids.size()); size_t ri=0;
        for(size_t p=0;p<req.prompt_ids.size();p++) {
            const int32_t b=int32_t(p); batch.token[b]=req.prompt_ids[p]; batch.pos[b]=b; batch.n_seq_id[b]=1; batch.seq_id[b][0]=0;
            batch.logits[b]=(ri<req.rows.size()&&req.rows[ri].prompt_position==p)?1:0;
            if(batch.logits[b]) ++ri;
        }
        if(ri!=req.rows.size()||llama_decode(ctx,batch)!=0) throw std::runtime_error("reference decode failed");
        llama_synchronize(ctx);
        for(size_t i=0;i<req.rows.size();i++) {
            const auto & q=req.rows[i]; if(q.gold_teacher_id<0||size_t(q.gold_teacher_id)>=nv) throw std::runtime_error("gold id outside GGUF vocabulary");
            const float * l=llama_get_logits_ith(ctx,int32_t(q.prompt_position)); if(!l) throw std::runtime_error("missing reference logits");
            double mx=-INFINITY; for(size_t t=0;t<nv;t++) { if(std::isnan(l[t])||l[t]==INFINITY) throw std::runtime_error("invalid reference logits"); mx=std::max(mx,double(l[t])); }
            double z=0; for(size_t t=0;t<nv;t++) z+=std::exp(double(l[t])-mx);
            const double logp=double(l[q.gold_teacher_id])-(mx+std::log(z));
            std::cout<<"{\"sample_id\":\""<<t64::json_escape(req.sample_id)<<"\",\"student_position\":"<<q.student_position
                     <<",\"gold_teacher_id\":"<<q.gold_teacher_id<<",\"teacher_gold_logp\":"<<logp
                     <<",\"teacher_gold_nll\":"<<-logp<<"}\n";
        }
    }
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model); return 0;
} catch(const std::exception & e) { std::cerr<<"teacher_nll_reference: "<<e.what()<<"\n"; return 1; }
