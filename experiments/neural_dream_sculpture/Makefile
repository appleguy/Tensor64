ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the installed libdragon prefix)
endif
BUILD_DIR ?= build
DREAM_CI4 ?= 0
DREAM_ART ?= 0
DREAM_FAMILY ?= 0
DREAM_UPSCALE ?= 0
DREAM_CAPTURE_PIXELS ?= 0
DREAM_FIXED ?= 0
DREAM_BG_TEX ?= 0
DREAM_BG_FAST ?= 0
DREAM_SCENE ?= 0
DREAM_NCA_ENABLE ?= 1
DREAM_NCA_PERIOD ?= 3
DREAM_ANCHOR_Q8 ?= 0
DREAM_TEX_PERIOD ?= 3
DREAM_PALETTE_CYCLE ?= 1
DREAM_PALETTE_STYLE ?= 0
DREAM_MESH_U ?= 24
DREAM_MESH_V ?= 12
DREAM_SYNC_FENCE ?= 0
DREAM_STAGED_FENCE ?= 0
ROM_NAME ?= dream_ci8
N64_ROM_TITLE = "Tensor64 Neural Dream"
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = filesystem
CFLAGS += -I. -DDREAM_CI4=$(DREAM_CI4) -DDREAM_ART=$(DREAM_ART) -DDREAM_FAMILY=$(DREAM_FAMILY) -DDREAM_UPSCALE=$(DREAM_UPSCALE) -DDREAM_CAPTURE_PIXELS=$(DREAM_CAPTURE_PIXELS) -DDREAM_FIXED=$(DREAM_FIXED) -DDREAM_BG_TEX=$(DREAM_BG_TEX) -DDREAM_BG_FAST=$(DREAM_BG_FAST) -DDREAM_SCENE=$(DREAM_SCENE) -DDREAM_NCA_ENABLE=$(DREAM_NCA_ENABLE) -DDREAM_NCA_PERIOD=$(DREAM_NCA_PERIOD) -DDREAM_ANCHOR_Q8=$(DREAM_ANCHOR_Q8) -DDREAM_TEX_PERIOD=$(DREAM_TEX_PERIOD) -DDREAM_PALETTE_CYCLE=$(DREAM_PALETTE_CYCLE) -DDREAM_PALETTE_STYLE=$(DREAM_PALETTE_STYLE) -DDREAM_MESH_U=$(DREAM_MESH_U) -DDREAM_MESH_V=$(DREAM_MESH_V) -DDREAM_SYNC_FENCE=$(DREAM_SYNC_FENCE) -DDREAM_STAGED_FENCE=$(DREAM_STAGED_FENCE)
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
.DEFAULT_GOAL := all
.PHONY: all clean
all: $(ROM_NAME).z64
$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf $(BUILD_DIR)/$(ROM_NAME).dfs
$(BUILD_DIR)/main.o: main.c nca_weights.h image_nca_weights.h image_nca_coral_weights.h image_nca_caustic_weights.h image_nca_coral_longtrain_shortguard_candidate.h ../../benchmarks/n64/crash_recovery.h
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
	rm -rf $(BUILD_DIR) dream_ci4.z64 dream_ci8.z64
