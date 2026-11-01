// Independent C++ readback of native T64RQ002 source-scoped C1 requests.
// Deliberately does NOT load any teacher model, GPU or sample prompt text.
#include "cache_format.hpp"
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "usage: c1_request_readback REQUESTS.bin SOURCE_VOCAB_WIDTH\n";
        return 2;
    }
    const auto requests=t64::read_requests(argv[1]);
    const auto width=std::stoul(argv[2]);
    if (width!=128000u && width!=131072u) throw std::runtime_error("not a nominated post-trained model width");
    std::set<std::string> names;
    uint64_t rows=0,content=0,terminal=0,prompt_tokens=0;
    for (const auto& req:requests) {
        if (!names.insert(req.sample_id).second) throw std::runtime_error("duplicate native request ID");
        if (req.prompt_ids.empty()) throw std::runtime_error("empty request");
        prompt_tokens+=req.prompt_ids.size();
        for (uint32_t j=0;j<req.rows.size();j++) {
            const auto& row=req.rows[j];
            if (row.prompt_position>=req.prompt_ids.size() ||
                row.gold_teacher_id<0 || uint32_t(row.gold_teacher_id)>=width ||
                row.gold_student_id>=16384) throw std::runtime_error("target native ID or position invalid");
            if (uint64_t(row.prompt_position)+1<req.prompt_ids.size()) {
                if (row.gold_teacher_id!=req.prompt_ids[row.prompt_position+1]) {
                    throw std::runtime_error("native next-token gold differs from actual encoded teacher context");
                }
                content++;
            } else {
                if (row.gold_student_id!=0) throw std::runtime_error("missing native diagnostic EOS target");
                terminal++;
            }
            rows++;
        }
    }
    if (requests.size()!=26 || rows==0 || terminal!=21)
        throw std::runtime_error("C1 record/teacher-turn dimensions changed");
    std::cout<<"PASS native_T64RQ002 requests="<<requests.size()<<" target_rows="<<rows
             <<" ordinary_teacher_forced_rows="<<content<<" terminal_diagnostics="<<terminal
             <<" prompt_tokens="<<prompt_tokens<<" source_vocab="<<width<<"\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"FAIL C1 score readback: "<<e.what()<<"\n"; return 1;
}
