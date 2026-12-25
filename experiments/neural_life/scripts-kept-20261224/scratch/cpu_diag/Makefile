ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the installed libdragon prefix)
endif
N64_ROM_TITLE = "Tensor64 CPU Diag"
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = filesystem
ROM_NAME ?= cpu_diag
BUILD_DIR ?= build
OBJS = $(BUILD_DIR)/main.o
include $(N64_INST)/include/n64.mk
all: $(ROM_NAME).z64
$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf $(BUILD_DIR)/$(ROM_NAME).dfs
$(BUILD_DIR)/$(ROM_NAME).elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
clean:
	rm -rf $(BUILD_DIR) $(ROM_NAME).z64
