#ifndef TB260_ROUTER_H
#define TB260_ROUTER_H

#include <stdbool.h>

enum { TB260_ROUTER_EXPERTS = 36 };
bool tb260_router_begin(void);
bool tb260_router_scores(unsigned layer, bool keep_steps, const float *state, float *scores);

#endif
