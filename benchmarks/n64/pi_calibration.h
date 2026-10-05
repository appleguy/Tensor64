#ifndef T64_PI_CALIBRATION_H
#define T64_PI_CALIBRATION_H

#include <stdbool.h>
#include <stdint.h>

bool t64_pi_calibration_run(bool memory_expanded, bool quiet, uint32_t stress_level);
bool t64_pi_research_run(bool memory_expanded);

#endif
