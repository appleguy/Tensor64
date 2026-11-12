N64_INST ?= /Users/tech/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
N64_ROM_TITLE = "Tensor64 Neural Composer S$(T64_SHAPE_STEPS_PER_SECOND)"
N64_ROM_ELFCOMPRESS = 0
T64_SHAPE_STEPS_PER_SECOND ?= 0
NC_RSP_ENABLE ?= 0
SYNTH_VOICES ?= 4
SCORE ?= demo
SEED ?= 0
BARS ?= 16
NC_VOICE_TAG := $(if $(filter 4,$(SYNTH_VOICES)),,_v$(SYNTH_VOICES))
SCORE_TAG := $(if $(filter planner,$(SCORE)),_planner_s$(SEED)_b$(BARS))
BUILD_DIR := build/shape$(T64_SHAPE_STEPS_PER_SECOND)_rsp$(NC_RSP_ENABLE)$(NC_VOICE_TAG)$(SCORE_TAG)
N64_MKDFS_ROOT := build/fsroot
TARGET := neural_composer_audio_s$(T64_SHAPE_STEPS_PER_SECOND)_rsp$(NC_RSP_ENABLE)$(NC_VOICE_TAG)$(SCORE_TAG)
ROOT := ../../..
CFLAGS += -DNC_RSP_ENABLE=$(NC_RSP_ENABLE) -DT64_SHAPE_STEPS_PER_SECOND=$(T64_SHAPE_STEPS_PER_SECOND) -DSYNTH_VOICES=$(SYNTH_VOICES) -O2 -I. -I$(BUILD_DIR) -I$(ROOT)/benchmarks/n64 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
ifeq ($(SCORE),planner)
CFLAGS += -DNC_AUDITION=1 -DNC_AUDITION_SEED=$(SEED) -DNC_AUDITION_BARS=$(BARS)
AUDITION_OBJECT := $(BUILD_DIR)/audition_evidence.o
else
endif
LDFLAGS += --wrap=debug_assert_func_f

OBJECTS = $(BUILD_DIR)/main.o $(BUILD_DIR)/t64s.o $(BUILD_DIR)/gru_shape.o \
    $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o \
    $(BUILD_DIR)/rsp_gemv_i8.o $(BUILD_DIR)/rsp_i8.o $(BUILD_DIR)/rsp_i8_ref.o $(AUDITION_OBJECT)

.PHONY: all test native clean variants
all: test native
native: $(TARGET).z64

variants: native
	@for v in 8 16 24; do \
	    $(MAKE) --no-print-directory SYNTH_VOICES=$$v native || exit 1; \
	    cp neural_composer_audio_s$(T64_SHAPE_STEPS_PER_SECOND)_rsp$(NC_RSP_ENABLE)_v$$v.z64 neural_composer_audio_v$$v.z64; \
	done

$(BUILD_DIR)/main.o: $(BUILD_DIR)/demo_score.h
$(BUILD_DIR)/demo_score.h: make_demo.py ../score.py ../phrase_planner.py
	cd $(ROOT) && python3 -m experiments.neural_composer.n64.make_demo \
	    --score $(SCORE) --seed $(SEED) --bars $(BARS) \
	    experiments/neural_composer/n64/$(BUILD_DIR)/demo.t64s \
	    experiments/neural_composer/n64/$(BUILD_DIR)/demo_score.h

$(BUILD_DIR)/crash_recovery.o: $(ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/audition_evidence.o: audition_evidence.c t64s.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS)

test: $(BUILD_DIR)/test_t64s $(BUILD_DIR)/test_gru_shape $(BUILD_DIR)/test_rsp_i8 $(BUILD_DIR)/test_fixedpoint_math $(BUILD_DIR)/test_sha256 $(BUILD_DIR)/demo_score.h
	$(BUILD_DIR)/test_t64s $(BUILD_DIR)/demo.t64s
	$(BUILD_DIR)/test_gru_shape
	$(BUILD_DIR)/test_rsp_i8
	$(BUILD_DIR)/test_fixedpoint_math
	$(BUILD_DIR)/test_sha256
$(BUILD_DIR)/test_t64s: test_t64s.c t64s.c t64s.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -O2 -I. \
	    test_t64s.c t64s.c -o $@

$(BUILD_DIR)/test_gru_shape: test_gru_shape.c gru_shape.c gru_shape.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -O2 -I. test_gru_shape.c gru_shape.c -o $@

$(BUILD_DIR)/test_rsp_i8: test_rsp_i8.c rsp_i8_ref.c rsp_i8.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -O2 -I. test_rsp_i8.c rsp_i8_ref.c -o $@

$(BUILD_DIR)/test_fixedpoint_math: test_fixedpoint_math.c fixedpoint_math.c fixedpoint_gru.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -O2 -I. test_fixedpoint_math.c fixedpoint_math.c -o $@

$(BUILD_DIR)/test_sha256: test_sha256.c sha256.c sha256.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -O2 -I. test_sha256.c sha256.c -o $@

HOST_CC ?= cc
clean:
	rm -rf build neural_composer_audio_s*.z64 neural_composer_audio_v*.z64 neural_composer_audio.z64
