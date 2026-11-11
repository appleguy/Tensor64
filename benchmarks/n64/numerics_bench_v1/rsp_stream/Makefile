N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR ?= obj
.DEFAULT_GOAL := all
N64_ROM_ELFCOMPRESS = 0
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 RSP VU diagnostic"
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
all: rsp_stream.z64
rsp_stream.z64: $(BUILD_DIR)/rsp_stream.elf
$(BUILD_DIR)/rsp_stream.elf: $(OBJS)
$(BUILD_DIR)/images.h: images.py cases.py ../../rsp_pairing_ident_probe/isa.py
	@mkdir -p $(BUILD_DIR)
	python3 images.py $@
$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/images.h
	$(CC) $(CFLAGS) -I$(BUILD_DIR) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../../sc64aux.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../../crash_recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@


$(BUILD_DIR)/t64_status.o: ../../common/t64_status.c ../../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<