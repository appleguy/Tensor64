ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

PROBE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 Pak RAS Row Pair"
N64_ROM_ELFCOMPRESS = 0
T64_RAS_BUILD_ID ?= sco225-pak-ras-rowpair-v1
T64_RAS_ROWPAIR_BUILD_ID ?= $(T64_RAS_BUILD_ID)
T64_RAS_PAK = 1
T64_RAS_READ_ONLY = 0
T64_RAS_SINGLE_CANDIDATE = 1
T64_RAS_FIELD = 3
T64_RAS_VALUE = 2

CFLAGS += -I. -I$(BUILD_DIR) \
	-DT64_RAS_BUILD_ID='"$(T64_RAS_BUILD_ID)"' \
	-DT64_RAS_ROWPAIR_BUILD_ID='"$(T64_RAS_ROWPAIR_BUILD_ID)"' \
	-DT64_RAS_PAK=$(T64_RAS_PAK) -DT64_RAS_READ_ONLY=$(T64_RAS_READ_ONLY) \
	-DT64_RAS_SINGLE_CANDIDATE=$(T64_RAS_SINGLE_CANDIDATE) \
	-DT64_RAS_FIELD=$(T64_RAS_FIELD) -DT64_RAS_VALUE=$(T64_RAS_VALUE) \
	-Wno-unused-function -Wno-unused-variable

include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 Pak RAS Row Pair"
LDFLAGS += --wrap=debug_assert_func_f -e,t64_stack_entry

N64_SHARED := $(PROBE_DIR)/..
RAS_DIR := $(N64_SHARED)/rdram_ras_probe
OBJS = $(BUILD_DIR)/t64_stack_entry.o $(BUILD_DIR)/main.o \
	$(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all generate_cases clean
all: t64_rdram_pak_ras_rowpair.z64
	@mkdir -p $(BUILD_DIR)
	cp $< $(BUILD_DIR)/$<

generate_cases: gen_cases.py
	@mkdir -p $(BUILD_DIR)
	python3 $(PROBE_DIR)/gen_cases.py --outdir $(BUILD_DIR)

$(BUILD_DIR)/cases_gen.h $(BUILD_DIR)/case_list.json: generate_cases

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/cases_gen.h $(RAS_DIR)/main.c $(RAS_DIR)/record_format.h \
	$(N64_SHARED)/crash_recovery.h $(N64_SHARED)/sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $(PROBE_DIR)/main.c

$(BUILD_DIR)/t64_stack_entry.o: $(RAS_DIR)/t64_stack_entry.S
	@mkdir -p $(dir $@)
	$(CC) -c $(ASFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: $(N64_SHARED)/sc64aux.c $(N64_SHARED)/sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/crash_recovery.o: $(N64_SHARED)/crash_recovery.c $(N64_SHARED)/crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_rdram_pak_ras_rowpair.elf: $(OBJS)

t64_rdram_pak_ras_rowpair.z64: $(BUILD_DIR)/t64_rdram_pak_ras_rowpair.elf

clean:
	rm -rf $(BUILD_DIR) t64_rdram_pak_ras_rowpair.z64



$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<