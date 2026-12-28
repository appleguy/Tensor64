.DEFAULT_GOAL := all

ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the libdragon installation prefix)
endif

SOURCE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
CORE_DIR ?= $(SOURCE_DIR)
BUILD_DIR ?= build
TB_CONTEXT ?= 128
ifneq ($(TB_CONTEXT),128)
$(error The N64 target requires TB_CONTEXT=128 including prompt and reply. Use the PC build for other sizes)
endif
MODEL_PATH ?= /T64/TB360.GGUF

include $(N64_INST)/include/n64.mk

N64_ROM_TITLE = "TinyBrainBot v6"
N64_ROM_ELFCOMPRESS = 0
N64_CFLAGS += -O3 -fno-fast-math -ffp-contract=off
CPPFLAGS += -I$(CORE_DIR) -DTB_N64 -DTB_CONTEXT=$(TB_CONTEXT) '-DTB_MODEL_PATH="$(MODEL_PATH)"'

.PHONY: all
all: tinybrain.z64

$(BUILD_DIR)/tinybrain.elf: $(addprefix $(BUILD_DIR)/,main.o sd_reader.o tinybrain.o vocab.o)
$(BUILD_DIR)/headcache.elf: $(addprefix $(BUILD_DIR)/,main_cache.o sd_reader.o headcache.o vocab.o)

$(BUILD_DIR)/main_cache.o: $(SOURCE_DIR)/main.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/prompts.h
$(BUILD_DIR)/headcache.o: $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/vocab.h
$(BUILD_DIR)/main_cache.o $(BUILD_DIR)/headcache.o:
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DTB_HEAD_CACHE -c $< -o $@

$(BUILD_DIR)/main.o: $(SOURCE_DIR)/main.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/prompts.h
$(BUILD_DIR)/sd_reader.o: $(SOURCE_DIR)/sd_reader.c $(SOURCE_DIR)/sd_reader.h $(SOURCE_DIR)/sectors.h
$(BUILD_DIR)/tinybrain.o: $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h
$(BUILD_DIR)/vocab.o: $(CORE_DIR)/vocab.c $(CORE_DIR)/tinybrain.h
$(BUILD_DIR)/coretest.elf: $(BUILD_DIR)/coretest.o $(BUILD_DIR)/vocab.o
$(BUILD_DIR)/coretest.o: $(CORE_DIR)/test_core.c $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/vocab.h $(CORE_DIR)/prompts.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DTB_N64_TEST -c $< -o $@

$(addprefix $(BUILD_DIR)/,main.o sd_reader.o tinybrain.o vocab.o):
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

.DELETE_ON_ERROR:
-include $(wildcard $(BUILD_DIR)/*.d)
