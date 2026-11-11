N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 G3 Tile Epilogue"
CFLAGS += -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
.PHONY: all
all: g3_tile_epilogue_probe.z64
g3_tile_epilogue_probe.z64: $(BUILD_DIR)/g3_tile_epilogue_probe.elf
$(BUILD_DIR)/g3_tile_epilogue_probe.elf: $(OBJS)
$(BUILD_DIR)/unpack_dots.h: ../heldout_x5_v6/x5v6_common.h
	@mkdir -p $(dir $@)
	@awk '/^static inline void unpack_dots\(/ { copying=1 } copying {print} copying && /^}/ {exit}' $< > $@
	@grep -q '^static inline void unpack_dots(' $@
$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/unpack_dots.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(BUILD_DIR) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<