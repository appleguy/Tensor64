N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
BUILD_DIR := obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 SC64 Profiler"
CFLAGS += -I.. -O2
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
.PHONY: all clean
all: raw.z64
	python3 configure.py raw.z64 profiler.z64 4k --initialize
raw.z64: $(BUILD_DIR)/raw.elf
$(BUILD_DIR)/raw.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf obj profiler.z64 raw.z64
