N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR ?= obj
PROBE_BUILD_ID ?= store-sync-v1
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -I$(BUILD_DIR) -DPROBE_BUILD_ID='"$(PROBE_BUILD_ID)"'
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 Store Sync"
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/measure.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o
all: store_sync_cpu.z64
$(BUILD_DIR)/generated.stamp: generate.py ../gen_probe.py
	@mkdir -p $(BUILD_DIR)
	python3 generate.py --outdir $(BUILD_DIR)
	@touch $@
$(BUILD_DIR)/main.o: ../main.c $(BUILD_DIR)/generated.stamp
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/measure.o: ../measure.S
	@mkdir -p $(BUILD_DIR)
	$(CC) $(ASFLAGS) -c $< -o $@
$(BUILD_DIR)/kernels.o: $(BUILD_DIR)/generated.stamp
	$(CC) $(ASFLAGS) -c $(BUILD_DIR)/kernels.S -o $@
$(BUILD_DIR)/crash_recovery.o: ../../crash_recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../../sc64aux.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/store_sync_cpu.elf: $(OBJS)
store_sync_cpu.z64: $(BUILD_DIR)/store_sync_cpu.elf
