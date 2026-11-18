N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR ?= obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 Head Epilogue"
include $(N64_INST)/include/n64.mk
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
LDFLAGS += --wrap=debug_assert_func_f -Map=$(BUILD_DIR)/epilogue.map
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/t64_status.o
all: epilogue.z64
epilogue.z64: $(BUILD_DIR)/epilogue.elf
$(BUILD_DIR)/epilogue.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c ../../../../codesign/numerics_v1/epilogue_candidate.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../../crash_recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../../sc64aux.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: ../../common/t64_status.c ../../common/t64_status.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
