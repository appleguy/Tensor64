ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the existing native libdragon prefix)
endif
BUILD_DIR ?= build
PYTHON ?= /Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python
PROBE_BUILD_ID ?= unbuilt
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
CFLAGS += -I$(BUILD_DIR) -DPROBE_BUILD_ID='"$(PROBE_BUILD_ID)"'
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 CPU Pipe Ident"
LDFLAGS += --wrap=debug_assert_func_f -Map=$(BUILD_DIR)/probe.map
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/measure.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/sc64aux.o

.PHONY: all
all: cpu_pipeline_ident_probe.z64

$(BUILD_DIR)/generated.stamp: gen_probe.py
	@mkdir -p $(BUILD_DIR)
	$(PYTHON) gen_probe.py --outdir $(BUILD_DIR)
	@touch $@

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/generated.stamp
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/measure.o: measure.S
	@mkdir -p $(BUILD_DIR)
	$(CC) $(ASFLAGS) -c $< -o $@
$(BUILD_DIR)/kernels.o: $(BUILD_DIR)/generated.stamp
	$(CC) $(ASFLAGS) -c $(BUILD_DIR)/kernels.S -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/cpu_pipeline_ident_probe.elf: $(OBJS)
cpu_pipeline_ident_probe.z64: $(BUILD_DIR)/cpu_pipeline_ident_probe.elf

$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
