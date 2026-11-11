ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the existing native libdragon toolchain prefix)
endif

.DEFAULT_GOAL := all
BUILD_DIR ?= build
TH_ROM_NAME ?= rsp_tick_holdout_v1
N64_ROM_ELFCOMPRESS := 0
N64_ROM_TITLE := "T64 Tick Holdout V1"
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
CFLAGS += -I. -DTH_BUILD_ID='"$(TH_BUILD_ID)"'
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f

UCODES := rsp_tick_holdout_0000 rsp_tick_holdout_0128 rsp_tick_holdout_0512 rsp_tick_holdout_2048
OBJS := $(BUILD_DIR)/main.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o \
	$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all generate
all: $(TH_ROM_NAME).z64

$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c ../crash_recovery.c -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c ../sc64aux.c -o $@
$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES))): $(addsuffix .S,$(UCODES))
$(BUILD_DIR)/$(TH_ROM_NAME).elf: $(OBJS)
$(BUILD_DIR)/rsp_tick_holdout_v1.elf: $(OBJS)

-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<