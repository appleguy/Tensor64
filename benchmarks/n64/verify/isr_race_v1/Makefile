# Bounded model check of the interrupt-chained PI ring (ANALYTIC, not MEASURED). `make check` builds and runs everything.
CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-copy
W7 := ../../w7_overlap_v1
X5 := ../../heldout_x5_v4
OUT := build

all: $(OUT)/mc_w7 $(OUT)/mc_x5v4

# Mechanical type substitution only: volatile uint32_t / int32_t -> instrumented shared words (sh_types.h).
SUBST = sed -E 's/volatile uint32_t/sh_u32/g; s/volatile int32_t/sh_s32/g'
$(OUT)/gen/w7/w7_chain.h: $(W7)/w7_chain.h $(W7)/w7_ring_sched.h
	mkdir -p $(dir $@)
	$(SUBST) $(W7)/w7_chain.h > $@
	$(SUBST) $(W7)/w7_ring_sched.h > $(dir $@)w7_ring_sched.h
$(OUT)/gen/x5v4/x5v4_chain.h: $(X5)/x5v4_chain.h $(X5)/x5v4_ring_sched.h
	mkdir -p $(dir $@)
	$(SUBST) $(X5)/x5v4_chain.h > $@
	$(SUBST) $(X5)/x5v4_ring_sched.h > $(dir $@)x5v4_ring_sched.h

$(OUT)/mc_w7: isr_race_mc.cpp sh_types.h $(OUT)/gen/w7/w7_chain.h
	$(CXX) $(CXXFLAGS) -I $(OUT)/gen/w7 -I . -DCHAIN_HDR='"w7_chain.h"' isr_race_mc.cpp -o $@
$(OUT)/mc_x5v4: isr_race_mc.cpp sh_types.h $(OUT)/gen/x5v4/x5v4_chain.h
	$(CXX) $(CXXFLAGS) -I $(OUT)/gen/x5v4 -I . -DX5V4 -DCHAIN_HDR='"x5v4_chain.h"' isr_race_mc.cpp -o $@

check: all
	python3 run_checks.py

clean:
	rm -rf $(OUT)
.PHONY: all check clean
