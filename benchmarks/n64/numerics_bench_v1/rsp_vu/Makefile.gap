N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR ?= obj-gap
.DEFAULT_GOAL := all
N64_ROM_ELFCOMPRESS = 0
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 RSP VU gap"
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
all: rsp_vu_gap.z64
rsp_vu_gap.z64: $(BUILD_DIR)/rsp_vu_gap.elf
$(BUILD_DIR)/rsp_vu_gap.elf: $(OBJS)
$(BUILD_DIR)/images.h: gap_images.py gap_cases.py images.py cases.py ../../rsp_pairing_ident_probe/isa.py
	@mkdir -p $(BUILD_DIR)
	python3 gap_images.py $@
$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/images.h
	$(CC) $(CFLAGS) -I$(BUILD_DIR) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../../sc64aux.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../../crash_recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
