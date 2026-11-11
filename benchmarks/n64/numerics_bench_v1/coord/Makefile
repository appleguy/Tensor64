N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR ?= obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 Coordination"
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/rsp_coord.o $(BUILD_DIR)/rsp_irq.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
all: coord.z64
coord.z64: $(BUILD_DIR)/coord.elf
$(BUILD_DIR)/coord.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../../sc64aux.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../../crash_recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@


$(BUILD_DIR)/t64_status.o: ../../common/t64_status.c ../../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<