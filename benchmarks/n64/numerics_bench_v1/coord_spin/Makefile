N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR ?= obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 Coord Spin"
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/rsp_status.o $(BUILD_DIR)/rsp_sema.o $(BUILD_DIR)/rsp_mail.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
all: coord_spin.z64
coord_spin.z64: $(BUILD_DIR)/coord_spin.elf
$(BUILD_DIR)/coord_spin.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../../sc64aux.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../../crash_recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
