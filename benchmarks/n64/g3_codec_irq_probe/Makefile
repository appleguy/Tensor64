N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
PROJECT_ROOT := ../../..
SOURCE_DIR := .
FORMAT ?= 0
ifeq ($(filter $(FORMAT),0 1 2),)
$(error FORMAT must be 0, 1 or 2)
endif
BUILD_DIR := obj$(FORMAT)
ROM := probe$(FORMAT).z64
CFLAGS += -DCODEC_FORMAT=$(FORMAT) -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD 2>/dev/null || printf unknown)\"
RSPASFLAGS += -DCODEC_FORMAT=$(FORMAT)
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_ROM_TITLE = "T64 RSP Stopwatch"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

UCODES = rsp_stopwatch_baseline rsp_stopwatch_empty
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o \
       $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))

.PHONY: all
all: $(ROM)
$(ROM): $(BUILD_DIR)/g3_codec_irq_probe.elf
	$(N64_SYM) $< $<.sym
	cp $< $<.stripped
	$(N64_STRIP) -s $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --align 8
	printf 'NZL' | dd of=$@ bs=1 seek=59 conv=notrunc 2>/dev/null
	python3 append_pi_payload.py $@
$(BUILD_DIR)/g3_codec_irq_probe.elf: $(OBJS)
fixtures.h: gen_fixtures.py ../g3_codec_probe/codec.py
	python3 gen_fixtures.py
$(BUILD_DIR)/main.o: main.c fixtures.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf $(BUILD_DIR) $(ROM)
-include $(wildcard $(BUILD_DIR)/*.d)
