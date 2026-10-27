#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace t64 {

enum TokenFlag : uint8_t {
    kExact16k = 1u << 0,
    kBoundary = 1u << 1,
    kControl = 1u << 2,
    kEos = 1u << 3,
};

enum DropReason : uint8_t {
    kMapped = 0,
    kAddedControl = 1,
    kUnmappedEos = 2,
    kNonprojectable = 3,
    kNoStudentFirstPiece = 4,
    kPaddedVocabulary = 5,
    kOtherUnmapped = 6,
    kDropReasonCount = 7,
};

struct CacheRow {
    bool valid = false;
    double log_z = 0;
    double gold_logp = 0;
    double mapped_mass = 0;
    double subset16k_mass = 0;
    double eos_mass = 0;
    double control_mass = 0;
    double native_special_mass = 0;
    double boundary_probability = 0;
    double drop_mass[kDropReasonCount] = {};
    double retained_absolute[3] = {}; // K=32,64,128
    double retained_conditional[3] = {};
    double residual_conditional[3] = {1, 1, 1};
    double q_gold = 0;
    double q_sum_fp32 = 0;
    double tail_conditional = 1;
    std::vector<uint16_t> ids;
    std::vector<float> conditional_q;
    std::vector<float> conditional_logp;
};

CacheRow project_logits(const float * logits, size_t teacher_vocab,
                        const int32_t * projection, size_t student_vocab,
                        const uint8_t * flags, const uint8_t * drop_reason,
                        int32_t gold_teacher_id, uint32_t gold_student_id, uint32_t top_k);

uint16_t float_to_half(float x);
float half_to_float(uint16_t x);
std::string json_escape(const std::string & s);

} // namespace t64
