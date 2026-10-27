#include "../src/cache_math.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr size_t tv = 8, sv = 6;
    const float logits[tv] = {0.0f, 0.0f, -1.0f, -1.0f, -3.0f, -4.0f, -5.0f, -6.0f};
    const int32_t p1[tv] = {0, 0, 1, 2, -1, 3, -1, 5}; // duplicate destination exercises scatter-add
    const uint8_t flags[tv] = {0, t64::kExact16k | t64::kBoundary, t64::kBoundary, 0,
                               t64::kControl, t64::kEos | t64::kBoundary, 0, 0};
    const uint8_t drop[tv] = {0, 0, 0, 0, t64::kAddedControl, t64::kMapped, t64::kNoStudentFirstPiece, t64::kMapped};
    auto row = t64::project_logits(logits, tv, p1, sv, flags, drop, 3, 1, 4);
    assert(row.valid && row.ids.size() == 4 && row.conditional_logp.size() == 4);
    assert(row.conditional_q.size() == sv && std::abs(row.q_sum_fp32 - 1.0) < 1e-6);
    assert(std::abs(row.q_gold - row.conditional_q[1]) < 1e-12);
    assert(row.ids[0] == 0 && row.ids[1] == 1 && row.ids[2] == 2); // tied order is stable by student id
    assert(row.mapped_mass > 0.8 && row.mapped_mass < 1.0);
    assert(row.subset16k_mass > 0 && row.subset16k_mass < row.mapped_mass);
    assert(row.eos_mass > 0 && row.control_mass > 0);
    assert(std::abs(row.native_special_mass - (row.eos_mass + row.control_mass)) < 1e-12);
    assert(row.drop_mass[t64::kAddedControl] > 0 && row.drop_mass[t64::kNoStudentFirstPiece] > 0);
    assert(row.boundary_probability >= row.eos_mass);
    assert(row.retained_absolute[0] >= row.retained_absolute[1]);
    assert(row.retained_absolute[1] >= row.retained_absolute[2]);
    for (int i = 0; i < 3; ++i) assert(std::abs(row.retained_conditional[i] + row.residual_conditional[i] - 1.0) < 1e-6);
    assert(std::abs(row.retained_absolute[0] - row.mapped_mass) < 1e-6); // 32 bins cover this 6-id fixture
    double dropped = 0; for (double m : row.drop_mass) dropped += m;
    assert(std::abs(row.mapped_mass + dropped - 1.0) < 1e-12);
    double normalized = row.tail_conditional;
    for (float lp : row.conditional_logp) normalized += std::exp(lp);
    assert(std::abs(normalized - 1.0) < 1e-6);
    assert(std::abs(row.gold_logp - (double(logits[3]) - row.log_z)) < 1e-12);
    assert(sizeof(uint16_t) * row.ids.size() + sizeof(uint16_t) * row.conditional_logp.size() + sizeof(uint16_t) + 1 == 4 * 4 + 3);
    for (float f : {0.0f, 1.0f, -1.0f, 0.33325f, -11.125f}) assert(std::abs(t64::half_to_float(t64::float_to_half(f)) - f) < 0.001f);

    bool bad = false;
    float nan_logits[tv] = {0, 1, 2, 3, 4, 5, 6, NAN};
    try { (void)t64::project_logits(nan_logits, tv, p1, sv, flags, drop, 3, 1, 4); } catch (...) { bad = true; }
    assert(bad);
    std::cout << "cache_math_test: ok\n";
}
