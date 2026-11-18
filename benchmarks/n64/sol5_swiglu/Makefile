N64_INST ?= $(HOME)/.local/share/n64-toolchain
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon/toolchain prefix)
endif
export N64_INST

.DEFAULT_GOAL := all
BUILD_DIR ?= build
SOURCE_DIR = .
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "Tensor64 SOL5 SwiGLU"
CFLAGS += -I. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/probe_main.o \
	$(BUILD_DIR)/sol5_swiglu_rsp.o $(BUILD_DIR)/rsp_sol5_swiglu.o

.PHONY: all generate-lut host-test native clean
all: host-test native
generate-lut:
	python3 gen_lut.py

native: sol5_swiglu_probe.z64
sol5_swiglu_probe.z64: $(BUILD_DIR)/sol5_swiglu_probe.elf
$(BUILD_DIR)/sol5_swiglu_probe.elf: $(OBJS)

HOST_CC ?= cc
HOST_TEST = $(BUILD_DIR)/test_sol5_swiglu
HOST_CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -I.
host-test: $(HOST_TEST)
	./$(HOST_TEST)

$(HOST_TEST): test_sol5_swiglu.c sol5_swiglu_ref.c sol5_swiglu.h sol5_swiglu_lut.h | $(BUILD_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -o $@ test_sol5_swiglu.c sol5_swiglu_ref.c -lm

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/probe_main.o: probe_main.c sol5_swiglu_rsp.h sol5_swiglu.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sol5_swiglu_rsp.o: sol5_swiglu_rsp.c sol5_swiglu_rsp.h sol5_swiglu.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) sol5_swiglu_probe.z64 sol5_swiglu_probe.elf sol5_swiglu_probe.map


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
