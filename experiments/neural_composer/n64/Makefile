N64_INST ?= /Users/tech/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
N64_ROM_TITLE = "Tensor64 Neural Composer S$(T64_SHAPE_STEPS_PER_SECOND)"
N64_ROM_ELFCOMPRESS = 0
T64_SHAPE_STEPS_PER_SECOND ?= 0
BUILD_DIR := build/shape$(T64_SHAPE_STEPS_PER_SECOND)
N64_MKDFS_ROOT := build/fsroot
TARGET := neural_composer_audio_s$(T64_SHAPE_STEPS_PER_SECOND)
ROOT := ../../..
CFLAGS += -DT64_SHAPE_STEPS_PER_SECOND=$(T64_SHAPE_STEPS_PER_SECOND) -O2 -I. -I$(BUILD_DIR) -I$(ROOT)/benchmarks/n64 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f

OBJECTS = $(BUILD_DIR)/main.o $(BUILD_DIR)/t64s.o $(BUILD_DIR)/gru_shape.o \
    $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o

.PHONY: all test native clean
all: test native
native: $(TARGET).z64

$(BUILD_DIR)/main.o: $(BUILD_DIR)/demo_score.h
$(BUILD_DIR)/demo_score.h: make_demo.py ../score.py
	cd $(ROOT) && python3 -m experiments.neural_composer.n64.make_demo \
	    experiments/neural_composer/n64/$(BUILD_DIR)/demo.t64s \
	    experiments/neural_composer/n64/$(BUILD_DIR)/demo_score.h

$(BUILD_DIR)/crash_recovery.o: $(ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS)

test: $(BUILD_DIR)/test_t64s $(BUILD_DIR)/test_gru_shape $(BUILD_DIR)/demo_score.h
	$(BUILD_DIR)/test_t64s $(BUILD_DIR)/demo.t64s
	$(BUILD_DIR)/test_gru_shape
$(BUILD_DIR)/test_t64s: test_t64s.c t64s.c t64s.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -O2 -I. \
	    test_t64s.c t64s.c -o $@

$(BUILD_DIR)/test_gru_shape: test_gru_shape.c gru_shape.c gru_shape.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -O2 -I. test_gru_shape.c gru_shape.c -o $@

HOST_CC ?= cc
clean:
	rm -rf build neural_composer_audio_s*.z64 neural_composer_audio.z64
