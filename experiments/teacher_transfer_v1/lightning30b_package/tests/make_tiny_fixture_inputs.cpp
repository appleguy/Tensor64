#include "../src/cache_format.hpp"
#include "../src/cache_math.hpp"
#include "../src/backend_init.hpp"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc,char ** argv) try {
    if(argc!=3) { std::cerr<<"usage: make_tiny_fixture_inputs MODEL.gguf OUT_DIR\n"; return 2; }
    const std::string model_path=argv[1], out=argv[2];
    t64::backend_init(); auto mp=llama_model_default_params(); mp.vocab_only=true; mp.n_gpu_layers=0;
    llama_model * model=llama_model_load_from_file(model_path.c_str(),mp); if(!model) throw std::runtime_error("vocab-only model load failed");
    const llama_vocab * vocab=llama_model_get_vocab(model); const int32_t nv=llama_vocab_n_tokens(vocab);
    const int32_t bos=llama_vocab_bos(vocab);
    if(nv<64||nv>65535||bos<0||bos>=nv) throw std::runtime_error("tiny GGUF vocabulary/BOS outside fixture limits");
    const int32_t sv=std::min(nv,4096);
    { std::ofstream meta(out+"/student_vocab.txt"); if(!meta) throw std::runtime_error("cannot write fixture vocab size"); meta<<sv<<"\n"; }
    std::ofstream projection(out+"/projection.i32le",std::ios::binary), flags(out+"/teacher_flags.u8",std::ios::binary), drops(out+"/drop_reasons.u8",std::ios::binary);
    if(!projection||!flags||!drops) throw std::runtime_error("cannot write fixture tables");
    for(int32_t i=0;i<nv;i++) {
        t64::write_u32(projection,i<sv?uint32_t(i):uint32_t(-1));
        uint8_t flag=0; if(i%7==0) flag|=t64::kBoundary; if(i%5==0) flag|=t64::kExact16k;
        if(llama_vocab_is_eog(vocab,i)) flag|=t64::kEos|t64::kBoundary;
        flags.put(char(flag)); drops.put(char(i<sv?t64::kMapped:t64::kPaddedVocabulary));
    }
    t64::Request req; req.sample_id="tiny:0"; req.prompt_ids={bos,1,2,3,4,5};
    for(uint32_t p:{0u,2u,4u}) req.rows.push_back({p,p,int32_t(req.prompt_ids[p+1]),uint32_t(req.prompt_ids[p+1])});
    std::ofstream request(out+"/requests.bin",std::ios::binary);
    request.write("T64RQ002",8); t64::write_u32(request,2); t64::write_u32(request,1);
    t64::write_u32(request,uint32_t(req.sample_id.size())); t64::write_u32(request,uint32_t(req.prompt_ids.size())); t64::write_u32(request,uint32_t(req.rows.size()));
    request.write(req.sample_id.data(),std::streamsize(req.sample_id.size()));
    for(int32_t id:req.prompt_ids) t64::write_u32(request,uint32_t(id));
    for(const auto & r:req.rows) {
        t64::write_u32(request,r.prompt_position); t64::write_u32(request,r.student_position);
        t64::write_u32(request,uint32_t(r.gold_teacher_id)); t64::write_u32(request,r.gold_student_id);
    }
    llama_model_free(model);
    std::cout<<"fixture teacher_vocab="<<nv<<" student_vocab="<<sv<<" rows="<<req.rows.size()<<"\n";
    return 0;
} catch(const std::exception & e) { std::cerr<<"make_tiny_fixture_inputs: "<<e.what()<<"\n"; return 1; }
