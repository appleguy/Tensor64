ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
X5V6_D ?= 512
ifeq ($(strip $(X5V6_F)),)
$(error Set X5V6_F=1024 or 1344)
endif
X5V6_G ?= 3
X5V6_R ?= 2
X5V6_ENGRAM_REAL ?= 0
X5V6_MOE_E ?= 0
X5V6_MOE_EXPERT ?= 672
X5V6_MOE_ROUTER_GEMV ?= 0
X5V6_A2 ?= 0
X5V6_SD_BRAM ?= 0
X5V6_CTX ?= 128
X5V6_VOCAB ?= 8192
X5V6_FFN_DATA_PAD ?= 0
X5V6_CDB3 ?= 0
X5V6_CDB3_CONFIG_SHA ?= unbound
# Opt-in verification scratch reuse for physical comparison; default unchanged.
ifeq ($(X5V6_SD_VERIFY_REUSE),1)
CFLAGS += -DX5V6_SD_VERIFY_REUSE=1
endif
# Opt-in dense data-layout probe. The default has no added compiler flag.
ifneq ($(X5V6_FFN_DATA_PAD),0)
CFLAGS += -DX5V6_FFN_DATA_PAD=$(X5V6_FFN_DATA_PAD)
endif
# Opt-in stage-boundary SD service; defaults OFF.
ifeq ($(X5V6_SD_STAGE_CHECK),1)
CFLAGS += -DX5V6_SD_STAGE_CHECK=1
endif
# Opt-in CDB3 timed-window VI blanking. No extra CFLAGS in legacy builds.
ifeq ($(X5V6_VI_OFF),1)
CFLAGS += -DX5V6_VI_OFF=1
endif
# Opt-in dense CPU/RSP overlap; absent flags preserve the legacy command line.
ifeq ($(X5V6_OVERLAP),1)
CFLAGS += -DX5V6_OVERLAP=1 -DX5V6_TRACE_MAIN_CAP=32768
endif
# Opt-in fast PI DOM1 in the timed decode tokens. No extra CFLAGS in legacy builds.
ifeq ($(X5V6_PI_FAST),1)
T64_PI_PWD ?= 3
CFLAGS += -DX5V6_PI_FAST=1 -DT64_PI_PWD=$(T64_PI_PWD)
endif
# Opt-in per-stage state CRC probe (CDB3 console localization). No extra CFLAGS in legacy builds.
ifeq ($(X5V6_PROBE),1)
CFLAGS += -DX5V6_PROBE=1
endif
# Opt-in per-pack weight check (RSP lane-sum signature + CPU Fletcher + slow re-read). No extra CFLAGS in legacy builds.
ifeq ($(X5V6_WCHECK),1)
CFLAGS += -DX5V6_WCHECK=1
ifneq ($(X5V6_WCHECK_INJECT),)
CFLAGS += -DX5V6_WCHECK_INJECT=$(X5V6_WCHECK_INJECT) -DX5V6_WCHECK_INJ_STEP=$(X5V6_WCHECK_INJ_STEP)u -DX5V6_WCHECK_INJ_LAYER=$(X5V6_WCHECK_INJ_LAYER)u -DX5V6_WCHECK_INJ_MAT=$(X5V6_WCHECK_INJ_MAT)u -DX5V6_WCHECK_INJ_WORD=$(X5V6_WCHECK_INJ_WORD)u
endif
endif
# Opt-in 12x Engram rows packed 15 rows/sector. No extra CFLAGS in legacy builds.
ifeq ($(X5V6_ENGRAM_ROWS12),1)
CFLAGS += -DX5V6_ENGRAM_ROWS12=1
endif
# Opt-in ares emulator build (EMULATOR only). No extra CFLAGS in legacy builds.
ifeq ($(X5V6_EMU),1)
CFLAGS += -DX5V6_EMU=1
endif
# Opt-in A2 P3: router chunks inside the PI fence waits. No extra CFLAGS in legacy builds.
ifeq ($(X5V6_A2_ROUTER_DEFER),1)
CFLAGS += -DX5V6_A2_ROUTER_DEFER=1
ifneq ($(X5V6_ROUTER_CHUNK),)
CFLAGS += -DX5V6_ROUTER_CHUNK=$(X5V6_ROUTER_CHUNK)u
endif
endif
# Opt-in non-default context/vocab knobs; absent flags preserve the 8K/128 default build.
ifneq ($(X5V6_CTX),128)
CFLAGS += -DX5V6_CTX=$(X5V6_CTX)
endif
ifneq ($(X5V6_VOCAB),8192)
CFLAGS += -DX5V6_VOCAB=$(X5V6_VOCAB)
endif
# Opt-in learned CDB3 bindings (routers, early state, raw top-1 gate).
ifeq ($(X5V6_CDB3),1)
CFLAGS += -DX5V6_CDB3=1 -DX5V6_CDB3_CONFIG_SHA='"$(X5V6_CDB3_CONFIG_SHA)"'
endif
# Opt-in CDB3 CPU/RSP overlap (attention heads; FFN row chunks). No extra CFLAGS when off.
ifeq ($(X5V6_CDB3_OVL_ATTN),1)
CFLAGS += -DX5V6_CDB3_OVL_ATTN=1
endif
ifeq ($(X5V6_CDB3_OVL_FFN),1)
CFLAGS += -DX5V6_CDB3_OVL_FFN=1 -DX5V6_CDB3_FFN_CHUNK=$(X5V6_CDB3_FFN_CHUNK)
endif
# Opt-in fast CPU decode step (x5v6_cdb3_fast.h; the builder patches the staged sources). No extra CFLAGS when off.
ifneq ($(X5V6_CDB3_FAST),)
CFLAGS += -DX5V6_CDB3_FAST=$(X5V6_CDB3_FAST)
endif
# Extra compiler flags appended last (e.g. -O3 for the compiler-flag A/B); empty = the -O2 default build.
X5V6_OPT ?=
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/e2e_decoder_v1
ROM_BUILD_ID ?= missing
T64_SOURCE_SHA ?= unknown
# 1 = production: failure text reduced to the step name (see x5v6_common.h); default keeps the debug diagnostics.
X5V6_PROD ?= 0
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SOURCE_SHA='"$(T64_SOURCE_SHA)"' -DT64_SC64_DEV_RELAUNCH=0 -DT64_FALCON_STATUS_INDICATOR=0 -DE_F_CFG=$(X5V6_F) -DE_D_CFG=$(X5V6_D) -DE_LOOPS_CFG=4 -DX5V6_G=$(X5V6_G) -DX5V6_R=$(X5V6_R) -DX5V6_ENGRAM_REAL=$(X5V6_ENGRAM_REAL) -DX5V6_MOE_E=$(X5V6_MOE_E) -DX5V6_MOE_EXPERT=$(X5V6_MOE_EXPERT) -DX5V6_MOE_ROUTER_GEMV=$(X5V6_MOE_ROUTER_GEMV) -DX5V6_A2=$(X5V6_A2) -DX5V6_SD_BRAM=$(X5V6_SD_BRAM) -DX5V6_RDRAM_LIMIT=$(X5V6_RDRAM_LIMIT) -DX5V6_PROD=$(X5V6_PROD) -DW7_LATCH_IN_WINDOW_ERRORS=1
ifeq ($(X5V6_PROD),1)
CFLAGS += -DT64_HW_LOG_BYTES=31744u
endif
# Opt-in 160x32 status plane (t64_status.c); no extra CFLAGS in legacy builds.
ifeq ($(X5V6_STATUS_SMALL),1)
CFLAGS += -DT64_STATUS_SMALL=1
endif
include $(N64_INST)/include/n64.mk
# A non-default residual width must reach the RSP overlay too, not only C.
# No new flag for D512: preserve the shipped assembler command and binaries.
ifneq ($(X5V6_D),512)
RSPASFLAGS += -DE_D_CFG=$(X5V6_D)
endif
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off $(X5V6_OPT)
X5V6_TITLE_TAG = $(if $(filter 1,$(X5V6_ENGRAM_REAL)),R,)$(if $(filter-out 0,$(X5V6_MOE_E)),M$(X5V6_MOE_E),)
N64_ROM_TITLE = "T64 X5v6$(X5V6_TITLE_TAG) F$(X5V6_F) G$(X5V6_G)R$(X5V6_R)"
X5V6_ENGRAM_FILES = $(if $(filter 1,$(X5V6_ENGRAM_REAL)),engram_kv_fused.bin engram_norms.bin,engram_proj.bin)
DFS_FILES = x5_resident.bin $(foreach g,$(shell seq 0 $(shell expr $(X5V6_G) - 1)),x5v6_core_$(g).bin) $(X5V6_ENGRAM_FILES) prompts.bin
ifeq ($(X5V6_CDB3),1)
DFS_FILES := $(filter-out $(X5V6_ENGRAM_FILES),$(DFS_FILES)) x5_aux.bin
ifeq ($(X5V6_EMU),1)
DFS_FILES += cdb3_sd_index.bin cdb3_sd_sectors.bin
endif
endif
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o $(if $(filter 1,$(X5V6_PROBE)),$(BUILD_DIR)/e2e_probe.o,) $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/rsp_scaled_i4.o $(BUILD_DIR)/rsp_attention_kv.o
# Opt-in I-cache layout pad (x5v6_text_pad.c), linked right after main.o. No change to legacy builds.
ifneq ($(X5V6_TEXT_PAD),)
OBJS := $(BUILD_DIR)/main.o $(BUILD_DIR)/x5v6_text_pad.o $(filter-out $(BUILD_DIR)/main.o,$(OBJS))
LDFLAGS += --undefined=x5v6_text_pad
$(BUILD_DIR)/x5v6_text_pad.o: $(SOURCE_DIR)/x5v6_text_pad.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DX5V6_TEXT_PAD=$(X5V6_TEXT_PAD) -c $< -o $@
endif
.PHONY: all
all: e2e_decoder_v1.z64
e2e_decoder_v1.z64: $(BUILD_DIR)/e2e_decoder_v1.elf $(BUILD_DIR)/e2e_decoder_v1.dfs
$(BUILD_DIR)/e2e_decoder_v1.elf: $(OBJS)
$(BUILD_DIR)/e2e_decoder_v1.dfs: $(addprefix $(BUILD_DIR)/fsroot/,$(DFS_FILES))
$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/e2e_probe.o: $(SOURCE_DIR)/e2e_probe.c $(SOURCE_DIR)/e2e_probe.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)
