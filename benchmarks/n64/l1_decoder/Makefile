N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj

N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 R1 DECODER"
T64_PI_PWD ?= 3
DECODE_COUNT ?= 4
PIPELINE ?= 1
GQA ?= 1
BALANCE ?= 0
EDGE ?= 0
STARTS ?= 0
REUSE ?= 0
ROUTER_LUT ?= 0
ifeq ($(ROUTER_LUT),1)
CFLAGS += -DL1_ROUTER_LUT=1
$(BUILD_DIR)/main.o: router_lut.h
else ifneq ($(ROUTER_LUT),0)
$(error ROUTER_LUT must be 0 or 1)
endif
# Make the opt-in reversible without a clean, including the 1 -> 0 case.
.PHONY: force-router-check
$(BUILD_DIR)/router.config: force-router-check
	@mkdir -p $(@D)
	@printf '%s\n' '$(ROUTER_LUT)' > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; fi
$(BUILD_DIR)/main.o: $(BUILD_DIR)/router.config
SPLIT_TIME ?= 0
ifeq ($(SPLIT_TIME),1)
CFLAGS += -DL1_SPLIT_TIME=1
endif
ifeq ($(REUSE),1)
CFLAGS += -DL1_REUSE=1
endif
WIRE ?= 0
TV ?= 0
ifeq ($(TV),1)
CFLAGS += -DL1_TV=1 -DT64_STATUS_SMALL_W=320 -DT64_STATUS_SMALL_H=240 -DT64_STATUS_NO_SCREENSHOTS
$(BUILD_DIR)/main.o: story_tv.h story_text.h story.h
endif
ifneq ($(WIRE),0)
ifneq ($(EDGE),1)
$(error Wire study requires EDGE)
endif
CFLAGS += -DL1_WIRE=1
endif
ifeq ($(STARTS),1)
ifneq ($(EDGE),1)
$(error STARTS requires the page guard)
endif
ifeq ($(WIRE),0)
$(error STARTS requires a wire study with explicit transport records)
endif
CFLAGS += -DL1_CHECK_STARTS=1
$(BUILD_DIR)/main.o: start_heads.h $(BUILD_DIR)/start_heads.inc
$(BUILD_DIR)/start_heads.inc: start_heads.py capsule.bin manifest.json model.h
	mkdir -p $(BUILD_DIR)
	python3 -B start_heads.py --balance $(BALANCE) > $@.tmp
	mv $@.tmp $@
endif
ifeq ($(EDGE),1)
CFLAGS += -DL1_EDGE=1
$(BUILD_DIR)/main.o: page_guard.h $(BUILD_DIR)/page_heads.inc
$(BUILD_DIR)/page_heads.inc: page_heads.py capsule.bin manifest.json
	mkdir -p $(BUILD_DIR)
	python3 -B page_heads.py --wire $(WIRE) > $@.tmp
	mv $@.tmp $@
endif
SWEEP ?= 0
ifneq ($(SWEEP),0)
ifeq ($(SWEEP),2)
CFLAGS += -DL1_DISTANCE=1
$(BUILD_DIR)/main.o: distance.h $(BUILD_DIR)/sweep.inc
else
CFLAGS += -DL1_SWEEP=1
$(BUILD_DIR)/main.o: sweep.h $(BUILD_DIR)/sweep.inc
endif
$(BUILD_DIR)/sweep.inc: sweep.py capsule.bin manifest.json
	mkdir -p $(BUILD_DIR)
	python3 -B sweep.py > $@.tmp
	mv $@.tmp $@
endif
PULSE ?= 0
ifeq ($(PULSE),1)
CFLAGS += -DL1_PULSE=1
$(BUILD_DIR)/main.o: pulse.h
endif
PAGE_TEST ?= 0
ifeq ($(PAGE_TEST),1)
CFLAGS += -DL1_PAGE_TEST=1
$(BUILD_DIR)/l1_decoder.elf: $(BUILD_DIR)/rsp_dma_loop.o
$(BUILD_DIR)/rsp_dma_loop.o: rsp_dma_loop.S ../cpu_data_path_probe/rsp_dma_loop.S
$(BUILD_DIR)/main.o: page_test.h $(BUILD_DIR)/page_test.inc
$(BUILD_DIR)/page_test.inc: page_test.py page_heads.py capsule.bin manifest.json
	mkdir -p $(BUILD_DIR)
	python3 -B page_test.py > $@.tmp
	mv $@.tmp $@
endif
# Deploy build: no test fixtures, no USB logger, no verification diagnostics.
DEPLOY ?= 0
ifeq ($(DEPLOY),1)
ifneq ($(filter-out 0,$(EDGE) $(WIRE) $(STARTS) $(TV) $(SPLIT_TIME) $(PULSE) $(PAGE_TEST)),)
$(error DEPLOY=1 excludes the verification build (EDGE/WIRE/STARTS/TV/SPLIT_TIME/PULSE/PAGE_TEST))
endif
ifneq ($(SWEEP),0)
$(error DEPLOY=1 excludes the verification build (SWEEP))
endif
CFLAGS += -DL1_NO_FIXTURE -DT64_STATUS_NO_SCREENSHOTS
else ifneq ($(DEPLOY),0)
$(error DEPLOY must be 0 or 1)
endif
L1_DELAY_MS ?= 0
CFLAGS += -DL1_DELAY_MS=$(L1_DELAY_MS)
ifneq ($(filter 1 2,$(TRACE_PI)),)
ifneq ($(TRACE_POS),)
$(error Select one decoder trace at a time)
endif
CFLAGS += -DL1_TRACE_PI=$(TRACE_PI)
$(BUILD_DIR)/main.o: fingerprint.h refslice.h
endif
ifneq ($(TRACE_POS),)
CFLAGS += -DL1_TRACE_POS=$(TRACE_POS)
$(BUILD_DIR)/main.o: fingerprint.h refhash.h
endif
CFLAGS += -DL1_BALANCE=$(BALANCE) -DL1_GQA_RSP=$(GQA) -DL1_PIPELINE=$(PIPELINE) -DDECODE_COUNT=$(DECODE_COUNT) -DT64_STATUS_SMALL -DT64_PI_PWD=$(T64_PI_PWD) -I. -I.. -I$(BUILD_DIR) -O3 -Wall -Wno-error=unterminated-string-initialization
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

.PHONY: all
all: l1_decoder.z64
l1_decoder.z64: $(BUILD_DIR)/l1_decoder.elf
$(BUILD_DIR)/l1_decoder.elf: $(addprefix $(BUILD_DIR)/,main.o rsp_l1w4.o $(if $(filter 1,$(GQA)),rsp_l1gqa.o) sc64aux.o crash_recovery.o t64_status.o l1_sd_tier.o l1_overlay.o l1_sd_engram.o visitor_cart_reader.o visitor_cart_encode.o)
$(BUILD_DIR)/rsp_l1gqa.o: export CPATH := $(CURDIR)
$(BUILD_DIR)/rsp_l1gqa.o: rsp_l1gqa.S ../l1_gqa_probe/rsp_l1gqa.S $(BUILD_DIR)/dot8.inc
$(BUILD_DIR)/dot8.inc: ../l1_gqa_probe/schedule.py
	mkdir -p $(BUILD_DIR)
	python3 $<
$(BUILD_DIR)/rsp_l1w4.o: export CPATH := $(CURDIR)
$(BUILD_DIR)/rsp_l1w4.o: rsp_l1w4.S ../l1_w4_probe/rsp_l1w4.S $(BUILD_DIR)/options.inc
$(BUILD_DIR)/options.inc: ../l1_w4_probe/generate.py
	mkdir -p $(@D)
	PYTHONDONTWRITEBYTECODE=1 python3 -c 'import sys; sys.path.insert(0,"../l1_w4_probe"); import generate as g; from pathlib import Path; Path("obj/exact.inc").write_text(g.issue(False)); Path("obj/fast.inc").write_text(g.issue(True)); Path("obj/options.inc").write_text("#define W4_RSP_GUARD 0\n#define W4_RSP_REFINE 1\n")'
$(BUILD_DIR)/main.o: main.c decode.h stream.h attention.h ../l1_gqa_probe/l1_bridge.h rsp_backend.h ../common/t64_pi_profile.h model.h identity.h l1_sd_engram.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
# Step 3a: SD-tier tokenizer staging (g3 visitor sources live in a sibling dir,
# so the generic n64.mk %.o rule cannot pick them up).
$(BUILD_DIR)/l1_sd_tier.o: l1_sd_tier.c l1_sd_tier.h ../g3_champ16k_runtime_v1/visitor_cart_reader.h ../g3_champ16k_runtime_v1/visitor_cart_encode.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
# Step 3b: RDRAM code-overlay slot with SD backing (same-dir source, explicit
# rule for the header dependency).
$(BUILD_DIR)/l1_overlay.o: l1_overlay.c l1_overlay.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
# Step 3c: deploy Engram rows served from cartridge SD.
$(BUILD_DIR)/l1_sd_engram.o: l1_sd_engram.c l1_sd_engram.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/visitor_cart_reader.o: ../g3_champ16k_runtime_v1/visitor_cart_reader.c ../g3_champ16k_runtime_v1/visitor_cart_reader.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/visitor_cart_encode.o: ../g3_champ16k_runtime_v1/visitor_cart_encode.c ../g3_champ16k_runtime_v1/visitor_cart_reader.h ../g3_champ16k_runtime_v1/visitor_cart_encode.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
