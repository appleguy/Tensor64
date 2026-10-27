#include "cache_format.hpp"
#include "cache_math.hpp"
#include "backend_init.hpp"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <vector>

using Clock = std::chrono::steady_clock;

static void refuse_existing_outputs(const std::string & cache_path, const std::string & full_q_path) {
    namespace fs = std::filesystem;
    std::vector<fs::path> requested{fs::path(cache_path), fs::path(cache_path + ".jsonl")};
    if (!full_q_path.empty()) requested.emplace_back(full_q_path);
    std::vector<fs::path> keys;
    keys.reserve(requested.size());
    for (const auto & path : requested) {
        if (path.empty()) throw std::runtime_error("output path must not be empty");
        std::error_code ec;
        const fs::path absolute = fs::absolute(path, ec);
        if (ec) throw std::runtime_error("cannot resolve output path " + path.string() + ": " + ec.message());
        const fs::path key = fs::weakly_canonical(absolute, ec);
        if (ec) throw std::runtime_error("cannot normalize output path " + path.string() + ": " + ec.message());
        for (const auto & prior : keys) {
            if (key == prior) throw std::runtime_error("output paths collide: " + path.string());
        }
        keys.push_back(key);

        ec.clear();
        const fs::file_status status = fs::symlink_status(path, ec);
        if (ec && ec != std::errc::no_such_file_or_directory && ec != std::errc::not_a_directory)
            throw std::runtime_error("cannot inspect output path " + path.string() + ": " + ec.message());
        if (!ec && status.type() != fs::file_type::not_found)
            throw std::runtime_error("refusing to overwrite existing output: " + path.string());
    }
}

static std::vector<int32_t> read_i32_file(const std::string & p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + p);
    const auto n = in.tellg();
    if (n < 0 || n % 4) throw std::runtime_error("bad int32 file size: " + p);
    std::vector<int32_t> v(size_t(n) / 4);
    in.seekg(0);
    for (auto & x : v) x = t64::read_i32(in);
    return v;
}

static std::vector<uint8_t> read_u8_file(const std::string & p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + p);
    const auto n = in.tellg();
    if (n < 0) throw std::runtime_error("bad byte file size: " + p);
    std::vector<uint8_t> v(static_cast<size_t>(n), uint8_t{});
    in.seekg(0);
    if (!v.empty() && !in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n))) throw std::runtime_error("short byte file: " + p);
    return v;
}

static std::string unhex(const std::string & h) {
    if (h.size() != 64) throw std::runtime_error("map SHA-256 must have 64 hex digits");
    std::string s(32, '\0');
    auto d = [](char c) -> int { if (c >= '0' && c <= '9') return c-'0'; if (c >= 'a' && c <= 'f') return c-'a'+10; if (c >= 'A' && c <= 'F') return c-'A'+10; return -1; };
    for (size_t i=0;i<32;i++) { int a=d(h[2*i]), b=d(h[2*i+1]); if(a<0||b<0) throw std::runtime_error("invalid map SHA-256"); s[i]=char((a<<4)|b); }
    return s;
}

static void write_payload(std::ostream & out, const t64::CacheRow & r, uint32_t k) {
    if (!r.valid) {
        for (uint32_t i=0;i<k;i++) t64::write_u16(out, 65535);
        for (uint32_t i=0;i<k;i++) t64::write_u16(out, t64::float_to_half(-INFINITY));
        t64::write_u16(out, t64::float_to_half(0));
        out.put(char(0));
        return;
    }
    for (uint32_t i=0;i<k;i++) t64::write_u16(out, r.ids[i]);
    for (uint32_t i=0;i<k;i++) t64::write_u16(out, t64::float_to_half(r.conditional_logp[i]));
    t64::write_u16(out, t64::float_to_half(float(r.tail_conditional)));
    out.put(char(1));
}

static void write_stats(std::ostream & out, const t64::Request & req, const t64::RequestedRow & q,
                        const t64::CacheRow & r, uint64_t ordinal) {
    out << std::setprecision(12)
        << "{\"record\":" << ordinal
        << ",\"sample_id\":\"" << t64::json_escape(req.sample_id) << "\""
        << ",\"student_position\":" << q.student_position
        << ",\"teacher_prompt_position\":" << q.prompt_position
        << ",\"gold_teacher_id\":" << q.gold_teacher_id
        << ",\"gold_student_id\":" << q.gold_student_id
        << ",\"teacher_gold_logp\":" << r.gold_logp
        << ",\"teacher_gold_nll\":" << -r.gold_logp
        << ",\"q_valid\":" << (r.valid ? "true" : "false")
        << ",\"q_gold\":";
    if (r.valid) out << r.q_gold; else out << "null";
    out << ",\"q_sum_fp32\":" << r.q_sum_fp32
        << ",\"mapped_mass_pre_renorm\":" << r.mapped_mass
        << ",\"M_raw_projectable\":" << r.mapped_mass
        << ",\"subset16k_mass\":" << r.subset16k_mass
        << ",\"Z_subset\":" << r.subset16k_mass
        << ",\"subset16k_conditional_mass\":" << (r.mapped_mass > 0 ? r.subset16k_mass/r.mapped_mass : 0)
        << ",\"eos_mass\":" << r.eos_mass
        << ",\"control_mass\":" << r.control_mass
        << ",\"all_control_mass\":" << r.eos_mass+r.control_mass
        << ",\"native_special_mass\":" << r.native_special_mass
        << ",\"boundary_probability\":" << r.boundary_probability
        << ",\"retained_top32_abs\":" << r.retained_absolute[0]
        << ",\"retained_top64_abs\":" << r.retained_absolute[1]
        << ",\"retained_top128_abs\":" << r.retained_absolute[2]
        << ",\"retained_top32_conditional\":" << r.retained_conditional[0]
        << ",\"retained_top64_conditional\":" << r.retained_conditional[1]
        << ",\"retained_top128_conditional\":" << r.retained_conditional[2]
        << ",\"S32\":" << r.retained_conditional[0]
        << ",\"S64\":" << r.retained_conditional[1]
        << ",\"S128\":" << r.retained_conditional[2]
        << ",\"R32\":" << r.residual_conditional[0]
        << ",\"R64\":" << r.residual_conditional[1]
        << ",\"R128\":" << r.residual_conditional[2]
        << ",\"cache_tail_conditional\":" << r.tail_conditional
        << ",\"cache_valid\":" << (r.valid ? "true" : "false")
        << ",\"drop_reason_mass\":{\"added_control\":" << r.drop_mass[t64::kAddedControl]
        << ",\"unmapped_eos\":" << r.drop_mass[t64::kUnmappedEos]
        << ",\"nonprojectable\":" << r.drop_mass[t64::kNonprojectable]
        << ",\"no_student_first_piece\":" << r.drop_mass[t64::kNoStudentFirstPiece]
        << ",\"padded_vocabulary\":" << r.drop_mass[t64::kPaddedVocabulary]
        << ",\"other_unmapped\":" << r.drop_mass[t64::kOtherUnmapped] << "}}\n";
}

int main(int argc, char ** argv) try {
    if (argc != 12 && argc != 14) {
        std::cerr << "usage: cache_writer MODEL.gguf REQUESTS.bin P1.i32le FLAGS.u8 DROP.u8 MAP_SHA256 STUDENT_VOCAB OUT.cache K THREADS GPU_LAYERS [--full-q OUT.q32]\n";
        return 2;
    }
    const std::string model_path=argv[1], request_path=argv[2], map_path=argv[3], flags_path=argv[4], drop_path=argv[5];
    const std::string map_sha=argv[6], out_path=argv[8];
    std::string full_q_path;
    if (argc == 14) {
        if (std::string(argv[12]) != "--full-q" || !argv[13][0]) throw std::runtime_error("invalid full-q option");
        full_q_path=argv[13];
    }
    const uint32_t student_vocab=uint32_t(std::stoul(argv[7])), top_k=uint32_t(std::stoul(argv[9]));
    const int threads=std::stoi(argv[10]), gpu_layers=std::stoi(argv[11]);
    if (!student_vocab || student_vocab > 65535 || !top_k || top_k > student_vocab || threads < 1 || gpu_layers < 0)
        throw std::runtime_error("invalid runtime option");
    const std::string stats_path=out_path+".jsonl";
    refuse_existing_outputs(out_path, full_q_path);
    const auto requests=t64::read_requests(request_path);
    const auto projection=read_i32_file(map_path);
    const auto flags=read_u8_file(flags_path);
    const auto drops=read_u8_file(drop_path);
    if (projection.size()!=flags.size() || projection.size()!=drops.size()) throw std::runtime_error("P1, flag and drop tables differ in width");
    for (size_t i=0;i<projection.size();i++) if (projection[i]>=int32_t(student_vocab) || projection[i]<-1) throw std::runtime_error("P1 destination outside student vocabulary");
    size_t max_prompt=0; uint32_t max_rows=0; uint64_t nrows=0;
    for (const auto & r:requests) {
        max_prompt=std::max(max_prompt,r.prompt_ids.size()); max_rows=std::max<uint32_t>(max_rows,r.rows.size()); nrows+=r.rows.size();
        for (const auto & row:r.rows) if (row.gold_student_id>=student_vocab) throw std::runtime_error("gold student id outside student vocabulary");
    }
    if (max_prompt > UINT32_MAX || max_rows==0) throw std::runtime_error("request too large or empty");

    t64::backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=gpu_layers;
    llama_model * model=llama_model_load_from_file(model_path.c_str(),mp);
    if (!model) throw std::runtime_error("llama.cpp failed to load GGUF");
    const llama_vocab * vocab=llama_model_get_vocab(model);
    const size_t teacher_vocab=llama_vocab_n_tokens(vocab);
    if (projection.size()!=teacher_vocab) throw std::runtime_error("P1 width does not equal GGUF teacher vocabulary");
    if (max_prompt>size_t(llama_model_n_ctx_train(model))) throw std::runtime_error("request prompt exceeds model training context");
    auto cp=llama_context_default_params();
    cp.n_ctx=uint32_t(max_prompt); cp.n_batch=uint32_t(max_prompt); cp.n_ubatch=uint32_t(std::min<size_t>(max_prompt,512));
    cp.n_outputs_max=max_rows; cp.n_threads=threads; cp.n_threads_batch=threads; cp.n_seq_max=1; cp.kv_unified=true;
    llama_context * ctx=llama_init_from_model(model,cp);
    if (!ctx) { llama_model_free(model); throw std::runtime_error("llama.cpp failed to create context"); }

    llama_batch batch=llama_batch_init(int32_t(max_prompt),0,1);
    // Warm the selected backend/graph once, including requested vocabulary outputs.
    const auto & warm=requests.front();
    batch.n_tokens=int32_t(warm.prompt_ids.size());
    size_t wi=0;
    for(size_t p=0;p<warm.prompt_ids.size();p++) {
        if(warm.prompt_ids[p]<0||size_t(warm.prompt_ids[p])>=teacher_vocab) throw std::runtime_error("warm-up token out of teacher vocabulary");
        const int32_t b=int32_t(p); batch.token[b]=warm.prompt_ids[p]; batch.pos[b]=b; batch.n_seq_id[b]=1;
        batch.seq_id[b][0]=0; batch.logits[b]=0;
        if(wi<warm.rows.size()&&warm.rows[wi].prompt_position==p) { batch.logits[b]=1; ++wi; }
    }
    if(wi!=warm.rows.size()||llama_decode(ctx,batch)!=0) throw std::runtime_error("llama warm-up decode failed");
    llama_synchronize(ctx); llama_memory_clear(llama_get_memory(ctx),true);

    std::ofstream cache(out_path,std::ios::binary|std::ios::trunc), stats(stats_path,std::ios::trunc);
    if(!cache||!stats) throw std::runtime_error("cannot create cache output");
    std::ofstream full_q;
    if (!full_q_path.empty()) {
        full_q.open(full_q_path,std::ios::binary|std::ios::trunc);
        if (!full_q) throw std::runtime_error("cannot create full-q output");
        full_q.write("T64QF001",8); t64::write_u32(full_q,1); t64::write_u32(full_q,student_vocab); t64::write_u64(full_q,nrows);
    }
    cache.write("T64PC001",8); t64::write_u32(cache,1); t64::write_u32(cache,top_k);
    t64::write_u32(cache,uint32_t(teacher_vocab)); t64::write_u32(cache,student_vocab);
    for(int i=0;i<8;i++) cache.put(char((nrows>>(8*i))&0xff));
    cache.write(unhex(map_sha).data(),32);

    const auto begin=Clock::now(); uint64_t fed=0, ordinal=0;
    for (const auto & req:requests) {
        llama_memory_clear(llama_get_memory(ctx),true);
        batch.n_tokens=int32_t(req.prompt_ids.size());
        size_t ri=0;
        for(size_t p=0;p<req.prompt_ids.size();p++) {
            if(req.prompt_ids[p]<0||size_t(req.prompt_ids[p])>=teacher_vocab) throw std::runtime_error("prompt token out of teacher vocabulary");
            const int32_t b=int32_t(p); batch.token[b]=req.prompt_ids[p]; batch.pos[b]=b; batch.n_seq_id[b]=1;
            batch.seq_id[b][0]=0; batch.logits[b]=0;
            if(ri<req.rows.size()&&req.rows[ri].prompt_position==p) { batch.logits[b]=1; ++ri; }
        }
        if(ri!=req.rows.size()) throw std::runtime_error("cache row absent from prompt");
        if(llama_decode(ctx,batch)!=0) throw std::runtime_error("llama_decode failed");
        llama_synchronize(ctx); fed+=req.prompt_ids.size();
        for(size_t oi=0;oi<req.rows.size();oi++) {
            const auto & qr=req.rows[oi];
            const float * logits=llama_get_logits_ith(ctx,int32_t(req.rows[oi].prompt_position));
            if(!logits) throw std::runtime_error("llama.cpp omitted requested logits row");
            const auto row=t64::project_logits(logits,teacher_vocab,projection.data(),student_vocab,flags.data(),drops.data(),
                                               qr.gold_teacher_id,qr.gold_student_id,top_k);
            if (!full_q_path.empty()) for (float q : row.conditional_q) t64::write_f32(full_q,q);
            write_payload(cache,row,top_k); write_stats(stats,req,qr,row,ordinal++);
        }
    }
    if (!full_q_path.empty()) { full_q.flush(); if (!full_q) throw std::runtime_error("failed writing full-q output"); }
    batch.n_tokens=0; llama_batch_free(batch); llama_free(ctx); llama_model_free(model);
    const double elapsed=std::chrono::duration<double>(Clock::now()-begin).count();
    std::cerr<<std::fixed<<std::setprecision(3)<<"HOST forward+write seconds="<<elapsed<<" prompt_tokens="<<fed
             <<" prompt_tok_s="<<(elapsed>0?fed/elapsed:0)<<" rows="<<nrows<<" rows_s="<<(elapsed>0?nrows/elapsed:0)
             <<" payload_bytes_per_position="<<(4*top_k+3)<<"\n";
    return 0;
} catch(const std::exception & e) { std::cerr<<"cache_writer: "<<e.what()<<"\n"; return 1; }
