ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the installed libdragon prefix)
endif
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
SOURCE_DIR ?= .
PROJECT_ROOT ?= ../../..
ASSET_DIR ?= .
# A production backend supplies this API plus its unchanged G1 kernel objects.
BACKEND_OBJECTS ?= $(BUILD_DIR)/backend_unbound.o
ifeq ($(DEMO_L110),1)
G1_OBJ = $(G1_BUILD)/build/obj
BACKEND_OBJECTS = $(BUILD_DIR)/backend_l110.o $(BUILD_DIR)/tokenizer.o $(G1_OBJ)/e2e_core.o $(G1_OBJ)/rsp_scaled_i4.o $(G1_OBJ)/rsp_attention_kv.o
CFLAGS += -DE_CTX_CFG=256 -DT64_EXPERIMENTAL_SEGMENTED_ATTENTION=1
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
endif
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -I$(SOURCE_DIR) -I$(ASSET_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
N64_ROM_TITLE = "Ultra Convention"
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(addprefix $(BUILD_DIR)/,main.o demo.o relay.o crash_recovery.o sc64aux.o) $(BACKEND_OBJECTS)
.PHONY: all
all: convention_demo.z64
convention_demo.z64: $(BUILD_DIR)/convention_demo.elf
ifeq ($(DEMO_L110),1)
convention_demo.z64: $(BUILD_DIR)/convention_demo.dfs
$(BUILD_DIR)/convention_demo.dfs: $(BUILD_DIR)/fsroot/weights.bin
$(BUILD_DIR)/fsroot/weights.bin: $(G1_OBJ)/fsroot/weights.bin
	@mkdir -p $(dir $@)
	cp $< $@
endif
$(BUILD_DIR)/convention_demo.elf: $(OBJS)
$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)
