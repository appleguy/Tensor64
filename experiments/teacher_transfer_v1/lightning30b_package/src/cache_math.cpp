#include "cache_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace t64 {

uint16_t float_to_half(float value) {
    union { float f; uint32_t u; } v{value};
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int exp = int((v.u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = v.u & 0x7fffffu;
    if (((v.u >> 23) & 0xffu) == 0xffu) return uint16_t(sign | (mant ? 0x7e00u : 0x7c00u));
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    mant += 0x1000u;
    if (mant & 0x800000u) { mant = 0; ++exp; if (exp >= 31) return uint16_t(sign | 0x7c00u); }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            bits = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    union { uint32_t u; float f; } out{bits};
    return out.f;
}

CacheRow project_logits(const float * logits, size_t teacher_vocab,
                        const int32_t * projection, size_t student_vocab,
                        const uint8_t * flags, const uint8_t * drop_reason,
                        int32_t gold_teacher_id, uint32_t gold_student_id, uint32_t top_k) {
    if (!logits || !teacher_vocab || !projection || !student_vocab || !flags || !drop_reason || !top_k || top_k > student_vocab)
        throw std::invalid_argument("invalid projection input");
    if (gold_teacher_id < 0 || size_t(gold_teacher_id) >= teacher_vocab) throw std::invalid_argument("gold teacher id out of range");
    if (gold_student_id >= student_vocab) throw std::invalid_argument("gold student id out of range");
    double max_logit = -std::numeric_limits<double>::infinity();
    for (size_t t = 0; t < teacher_vocab; ++t) {
        if (std::isnan(logits[t]) || logits[t] == std::numeric_limits<float>::infinity())
            throw std::runtime_error("NaN or +inf in teacher logits");
        max_logit = std::max(max_logit, double(logits[t]));
    }
    if (!std::isfinite(max_logit)) throw std::runtime_error("teacher logits contain no finite value");
    if (!std::isfinite(logits[gold_teacher_id])) throw std::runtime_error("non-finite teacher gold-token logit");
    double denom = 0;
    for (size_t t = 0; t < teacher_vocab; ++t) denom += std::exp(double(logits[t]) - max_logit);
    if (!(denom > 0) || !std::isfinite(denom)) throw std::runtime_error("invalid teacher softmax normalizer");
    const double log_z = max_logit + std::log(denom);

    CacheRow out;
    out.log_z = log_z;
    out.gold_logp = double(logits[gold_teacher_id]) - log_z;
    std::vector<double> projected(student_vocab, 0.0);
    for (size_t t = 0; t < teacher_vocab; ++t) {
        const double p = std::exp(double(logits[t]) - log_z);
        if (flags[t] & kBoundary) out.boundary_probability += p;
        if (flags[t] & kEos) out.eos_mass += p;
        else if (flags[t] & kControl) out.control_mass += p;
        const int32_t sid = projection[t];
        if (sid >= 0 && size_t(sid) < student_vocab) {
            projected[size_t(sid)] += p;
            out.mapped_mass += p;
            if (flags[t] & kExact16k) out.subset16k_mass += p;
        } else {
            const uint8_t reason = drop_reason[t] < kDropReasonCount && drop_reason[t] != kMapped
                ? drop_reason[t] : kOtherUnmapped;
            out.drop_mass[reason] += p;
        }
    }
    out.native_special_mass = out.eos_mass + out.control_mass;
    out.valid = out.mapped_mass > 0;
    if (!out.valid) {
        out.ids.assign(top_k, 65535);
        out.conditional_q.assign(student_vocab, 0.0f);
        out.conditional_logp.assign(top_k, -std::numeric_limits<float>::infinity());
        out.tail_conditional = 0;
        return out;
    }

    out.conditional_q.resize(student_vocab);
    for (size_t sid = 0; sid < student_vocab; ++sid) {
        const double q = projected[sid] / out.mapped_mass;
        const float q32 = static_cast<float>(q);
        if (!std::isfinite(q32) || q32 < 0.0f) throw std::runtime_error("invalid projected fp32 q");
        out.conditional_q[sid] = q32;
        out.q_sum_fp32 += double(q32);
    }
    out.q_gold = out.conditional_q[gold_student_id];
    if (!std::isfinite(out.q_sum_fp32) || std::abs(out.q_sum_fp32 - 1.0) > 1e-6)
        throw std::runtime_error("projected fp32 q fails probability closure");

    std::vector<uint32_t> order(student_vocab);
    std::iota(order.begin(), order.end(), 0u);
    const size_t nsort = std::min<size_t>(student_vocab, std::max<uint32_t>(top_k, 128));
    auto greater = [&](uint32_t a, uint32_t b) {
        if (out.conditional_q[a] != out.conditional_q[b]) return out.conditional_q[a] > out.conditional_q[b];
        return a < b;
    };
    std::partial_sort(order.begin(), order.begin() + nsort, order.end(), greater);
    order.resize(nsort);
    const uint32_t ks[3] = {32, 64, 128};
    for (size_t j = 0; j < 3; ++j) {
        const size_t n = std::min<size_t>(ks[j], student_vocab);
        for (size_t i = 0; i < n; ++i) out.retained_conditional[j] += out.conditional_q[order[i]];
        out.retained_absolute[j] = out.retained_conditional[j] * out.mapped_mass;
        out.residual_conditional[j] = std::max(0.0, 1.0 - out.retained_conditional[j]);
    }
    double top_mass = 0;
    for (uint32_t i = 0; i < top_k; ++i) {
        const double p = out.conditional_q[order[i]];
        top_mass += p;
        out.ids.push_back(static_cast<uint16_t>(order[i]));
        out.conditional_logp.push_back(p > 0 ? static_cast<float>(std::log(p)) : -std::numeric_limits<float>::infinity());
    }
    out.tail_conditional = std::max(0.0, std::min(1.0, 1.0 - top_mass));
    return out;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: if (c < 0x20) out += '?'; else out += char(c);
        }
    }
    return out;
}

} // namespace t64
