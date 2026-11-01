#include "backend_init.hpp"
#include "c1_posttrained_admitted_launch_gpu1_policy_v2.hpp"
#include "c1_posttrained_cofit_memory_guard.hpp"
#include "cache_format.hpp"
#include "cache_math.hpp"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint64_t total_rows(const std::vector<t64::Request> & requests) {
    uint64_t n = 0;
    for (const auto & r : requests) n += r.rows.size();
    return n;
}

void write_u64(std::ostream & out, uint64_t x) {
    for (int i = 0; i < 8; ++i) out.put(char((x >> (8 * i)) & 0xff));
}

uint64_t read_u64(std::istream & in) {
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) {
        int c = in.get();
        if (c == std::char_traits<char>::eof()) throw std::runtime_error("short log-probability header");
        x |= uint64_t(uint8_t(c)) << (8 * i);
    }
    return x;
}

void read_exact(std::istream & in, char * dst, size_t n) {
    if (!in.read(dst, std::streamsize(n))) throw std::runtime_error("short log-probability data");
}

std::vector<double> normalized_logp(const float * logits, size_t vocab, int32_t gold) {
    double mx = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vocab; ++i) {
        const double v = logits[i];
        if (!std::isfinite(v)) throw std::runtime_error("non-finite model logit");
        mx = std::max(mx, v);
    }
    double sum = 0;
    for (size_t i = 0; i < vocab; ++i) sum += std::exp(double(logits[i]) - mx);
    const double logz = mx + std::log(sum);
    std::vector<double> out(vocab);
    for (size_t i = 0; i < vocab; ++i) out[i] = double(logits[i]) - logz;
    if (gold < 0 || size_t(gold) >= vocab) throw std::runtime_error("gold ID outside model vocabulary");
    return out;
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc != 9 && argc != 13) {
        std::cerr << "usage: c1_posttrained_score_admitted MODEL.gguf REQUESTS.bin reference|candidate REF_LOGP.bin OUTPUT.jsonl THREADS GPU_LAYERS SPLIT_MODE [--admitted-receipt PATH --admitted-receipt-sha256 HEX]\n";
        return 2;
    }
    const std::string model_path = argv[1], request_path = argv[2], mode = argv[3];
    const std::string ref_path = argv[4], output_path = argv[5];
    const int threads = std::stoi(argv[6]), gpu_layers = std::stoi(argv[7]);
    if (threads > t64_cofit::MAX_SCORER_THREADS) throw std::runtime_error("C1 cofit mode rejects >2 model CPU threads");
    const std::string split_name = argv[8];
    if (mode != "reference" && mode != "candidate") throw std::runtime_error("mode must be reference or candidate");
    if (threads <= 0 || gpu_layers < 0) throw std::runtime_error("threads must be positive and GPU layers nonnegative");
    enum llama_split_mode split_mode;
    if (split_name == "none") split_mode = LLAMA_SPLIT_MODE_NONE;
    else if (split_name == "layer") split_mode = LLAMA_SPLIT_MODE_LAYER;
    else if (split_name == "row") split_mode = LLAMA_SPLIT_MODE_ROW;
    else throw std::runtime_error("split mode must be none, layer, or row");
    if (ref_path == output_path) throw std::runtime_error("reference and score output paths must differ");
    if (std::filesystem::exists(output_path)) throw std::runtime_error("refusing to overwrite existing score output");
    if (mode == "reference" && std::filesystem::exists(ref_path))
        throw std::runtime_error("refusing to overwrite existing reference log-probability file");


    // Strict in-process gate: caller is the native supervisor's DIRECT child.
    // A checked wrapper launching an unguarded C++ child is not accepted.
    if (gpu_layers > 0) {
        if (argc != 13 || std::string(argv[9]) != "--admitted-receipt"
            || std::string(argv[11]) != "--admitted-receipt-sha256") {
            throw std::runtime_error("GPU scorer requires exactly the pinned native admitted receipt");
        }
        t64_posttrained_admission::verify_or_throw(argv[10], argv[12]);
    } else if (argc != 9) {
        throw std::runtime_error("CPU fixture must not claim an admitted GPU receipt");
    }
    t64_cofit::activate();
    const auto requests = t64::read_requests(request_path);
    size_t max_prompt = 0;
    uint32_t max_rows = 0;
    for (const auto & r : requests) {
        max_prompt = std::max(max_prompt, r.prompt_ids.size());
        max_rows = std::max<uint32_t>(max_rows, uint32_t(r.rows.size()));
    }
    const uint64_t expected_rows = total_rows(requests);

    std::ofstream ref_out;
    std::ifstream ref_in;
    if (mode == "reference") {
        ref_out.open(ref_path, std::ios::binary | std::ios::trunc);
        if (!ref_out) throw std::runtime_error("cannot create reference log-probability file");
        ref_out.write("T64LP001", 8);
    } else {
        ref_in.open(ref_path, std::ios::binary);
        if (!ref_in) throw std::runtime_error("cannot open reference log-probability file");
        char magic[8];
        read_exact(ref_in, magic, 8);
        if (std::string(magic, 8) != "T64LP001") throw std::runtime_error("bad reference log-probability magic");
    }

    t64::backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    mp.split_mode = split_mode;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) throw std::runtime_error("model load failed");
    const size_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (mode == "reference") {
        t64::write_u32(ref_out, uint32_t(vocab));
        write_u64(ref_out, expected_rows);
    } else {
        const uint32_t ref_vocab = t64::read_u32(ref_in);
        const uint64_t ref_rows = read_u64(ref_in);
        if (ref_vocab != vocab || ref_rows != expected_rows) throw std::runtime_error("reference vocabulary/row count mismatch");
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = uint32_t(max_prompt);
    cp.n_batch = uint32_t(max_prompt);
    cp.n_ubatch = uint32_t(std::min<size_t>(max_prompt, 512));
    cp.n_outputs_max = max_rows;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.n_seq_max = 1;
    cp.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation failed");
    llama_batch batch = llama_batch_init(int32_t(max_prompt), 0, 1);
    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create score output");
    output << std::setprecision(12);
    std::vector<float> ref_logp(vocab);
    uint64_t emitted = 0;
    uint64_t tokens_fed = 0;
    double forward_seconds = 0.0;

    for (const auto & req : requests) {
        llama_memory_clear(llama_get_memory(ctx), true);
        // RequestedRow positions are unique and increasing per T64RQ002 ABI.
        // The sparse scorer allocates only as many output logits as requested
        // rather than retaining every output of an entire prompt.
        std::vector<uint8_t> output_requested(req.prompt_ids.size(), 0);
        for (const auto & row : req.rows) {
            if (row.prompt_position >= output_requested.size() ||
                output_requested[row.prompt_position]) {
                throw std::runtime_error("duplicate/out-of-bounds native scorer output ordinal");
            }
            output_requested[row.prompt_position] = 1;
        }
        batch.n_tokens = int32_t(req.prompt_ids.size());
        for (size_t p = 0; p < req.prompt_ids.size(); ++p) {
            const int32_t b = int32_t(p);
            batch.token[b] = req.prompt_ids[p];
            batch.pos[b] = b;
            batch.n_seq_id[b] = 1;
            batch.seq_id[b][0] = 0;
            batch.logits[b] = output_requested[p];
        }
        const auto decode_start = std::chrono::steady_clock::now();
        if (llama_decode(ctx, batch) != 0) throw std::runtime_error("GGUF decode failed");
        llama_synchronize(ctx);
        forward_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_start).count();
        tokens_fed += req.prompt_ids.size();
        for (size_t output_ordinal = 0; output_ordinal < req.rows.size(); ++output_ordinal) {
            const auto & row = req.rows[output_ordinal];
            // llama.cpp b11716 output_resolve_row(i) expects RAW batch
            // TOKEN index i, then maps output_ids[i] to compact storage.
            // Do not pass output_ordinal here for sparse requested positions.
            const float * logits = llama_get_logits_ith(ctx, int32_t(row.prompt_position));
            if (!logits) throw std::runtime_error("missing requested logits row");
            const auto logp = normalized_logp(logits, vocab, row.gold_teacher_id);
            double kl = 0;
            if (mode == "reference") {
                for (size_t i = 0; i < vocab; ++i) {
                    const float x = float(logp[i]);
                    if (!std::isfinite(x)) throw std::runtime_error("non-finite normalized reference log-probability");
                    ref_out.write(reinterpret_cast<const char *>(&x), sizeof(x));
                }
                if (!ref_out) throw std::runtime_error("reference write failed");
            } else {
                read_exact(ref_in, reinterpret_cast<char *>(ref_logp.data()), vocab * sizeof(float));
                for (size_t i = 0; i < vocab; ++i) {
                    const double p = std::exp(double(ref_logp[i]));
                    kl += p * (double(ref_logp[i]) - logp[i]);
                }
            }
            output << "{\"window_id\":\"" << t64::json_escape(req.sample_id)
                   << "\",\"token_index\":" << row.student_position
                   << ",\"gold_teacher_id\":" << row.gold_teacher_id
                   << ",\"gold_nll_nats\":" << -logp[size_t(row.gold_teacher_id)];
            if (mode == "candidate") output << ",\"kl_nats\":" << kl;
            output << "}\n";
            ++emitted;
        }
    }
    if (emitted != expected_rows) throw std::runtime_error("score row count mismatch");
    if (mode == "candidate" && ref_in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing reference log-probability rows");
    if (mode == "reference") {
        ref_out.flush();
        if (!ref_out) throw std::runtime_error("reference flush failed");
    }
    output.flush();
    if (!output) throw std::runtime_error("score output flush failed");
    const double forward_tok_s = forward_seconds > 0 ? double(tokens_fed) / forward_seconds : 0.0;
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    std::cout << std::setprecision(8) << "mode=" << mode << " rows=" << emitted << " vocab=" << vocab
              << " tokens_fed=" << tokens_fed << " forward_seconds=" << forward_seconds
              << " forward_tok_s=" << forward_tok_s << "\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << "stagea_score: " << e.what() << "\n";
    return 1;
}
