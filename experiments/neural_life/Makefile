ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the installed libdragon prefix)
endif
N64_ROM_TITLE = "Tensor64 Neural Life"
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = filesystem
ROM_NAME ?= neural_life_v1
BUILD_DIR ?= build
LIFE_PARTICLES ?= 1
LIFE_HIRES ?= 0
LIFE_INTERLACED ?= 0
LIFE_VIDEO_BARS ?= 0
LIFE_FRAMEBUFFERS ?= 1
LIFE_COMPACT_VIDEO ?= 1
LIFE_CPU_VIDEO_DIAG ?= 0
LIFE_NEURAL_STRIDE ?= 4
LIFE_VIEW_WORLD ?= 1
LIFE_CAPTURE_PIXELS ?= 0
LIFE_CAPTURE_AT ?= 179
LIFE_CAPTURE_SERIES ?= 0
LIFE_SERIES_SCALE ?= 1
CFLAGS += -DLIFE_PARTICLES=$(LIFE_PARTICLES) -DLIFE_HIRES=$(LIFE_HIRES) -DLIFE_INTERLACED=$(LIFE_INTERLACED) -DLIFE_VIDEO_BARS=$(LIFE_VIDEO_BARS) -DLIFE_FRAMEBUFFERS=$(LIFE_FRAMEBUFFERS) -DLIFE_COMPACT_VIDEO=$(LIFE_COMPACT_VIDEO) -DLIFE_CPU_VIDEO_DIAG=$(LIFE_CPU_VIDEO_DIAG) -DLIFE_CAPTURE_PIXELS=$(LIFE_CAPTURE_PIXELS) -DLIFE_CAPTURE_AT=$(LIFE_CAPTURE_AT) -DLIFE_NEURAL_STRIDE=$(LIFE_NEURAL_STRIDE) -DLIFE_VIEW_WORLD=$(LIFE_VIEW_WORLD) -DLIFE_CAPTURE_SERIES=$(LIFE_CAPTURE_SERIES) -DLIFE_SERIES_SCALE=$(LIFE_SERIES_SCALE)
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
.DEFAULT_GOAL := all
.PHONY: all clean
all: $(ROM_NAME).z64
$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf $(BUILD_DIR)/$(ROM_NAME).dfs
$(BUILD_DIR)/main.o: main.c weights.h ../../benchmarks/n64/crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/sc64aux.o: ../../benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/crash_recovery.o: ../../benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/$(ROM_NAME).elf: $(OBJS)
clean:
	rm -rf $(BUILD_DIR) $(ROM_NAME).z64
