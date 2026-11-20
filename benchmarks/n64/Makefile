ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

.DEFAULT_GOAL := all

BUILD_DIR = build
SOURCE_DIR = .
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_ELFCOMPRESS = 0
MODEL_TRACE_FILE ?=
MODEL_WEIGHTS_FILE ?=
MODEL_TOKENIZER_FILE ?=
MODEL_PROMPT_FIXTURE ?= 3
MODEL_FULL_LOGITS ?= 0
MODEL_FULL_LOGITS_EXTENDED ?= 0
MODEL_LIFECYCLE ?= 0
MODEL_DECODE_TOKENS ?= 100
MODEL_RSP ?= 0
MODEL_RSP_STAGED_NON_READOUT ?= $(MODEL_RSP)
MODEL_RSP_DIRECT_READOUT ?= 0
MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS ?= 0
MODEL_PROFILE ?= 0
MODEL_NUMERIC_TRACE ?= 0
MODEL_NUMERIC_TRACE_POSITION_START ?= 52
MODEL_NUMERIC_TRACE_POSITION_END ?= 56
MODEL_FFN_SUBSTEP_TRACE ?= 0
MODEL_TRACE_ONLY ?= 0
MODEL_SMOL_STREAM_PROBE ?= 0
MODEL_SMOL_LAYER_PROBE ?= 0
MODEL_SMOL_BLOCK_PROBE ?= 0
MODEL_SMOL_DECODER ?= 0
MODEL_FALCON_DECODER ?= 0
MODEL_FALCON_W8 ?= 0
MODEL_FALCON_W8_RSP ?= 0
MODEL_FALCON_STATE_LOAD ?= 0
MODEL_FALCON_STATE_CRC ?= 0
MODEL_FALCON_STATE_FILE ?=
MODEL_FALCON_SD_BANK ?= 0
MODEL_FALCON_SD_BASE_LBA ?= 9400000
MODEL_FALCON_SD_PACK_BYTES ?= 0
MODEL_FALCON_SD_TEST_FS ?= 0
MODEL_FALCON_RESIDENT_BYTES ?= 0
MODEL_FALCON_TOKEN_CRC ?= 0
MODEL_FALCON_LAYER_CRC ?= 0
MODEL_HARDWARE_TELEMETRY ?= 0
ROM_BUILD_ID ?= none
MODEL_RESOURCE_OVERLAP ?= 0
MODEL_COST_PRIMITIVES ?= 0
U05_RSP_DIAGNOSTICS ?= 0
COST_PRIMITIVE_SCOPE ?= all
# Optional matched physical PI experiment: fixed source modulo 64 KiB.
COST_PI_MATCHED_SOURCE_MOD64K ?= -1
ifeq ($(COST_PRIMITIVE_SCOPE),all)
COST_PRIMITIVE_SCOPE_ID := 0
else ifeq ($(COST_PRIMITIVE_SCOPE),pi_small)
COST_PRIMITIVE_SCOPE_ID := 1
else ifeq ($(COST_PRIMITIVE_SCOPE),pi_large)
COST_PRIMITIVE_SCOPE_ID := 2
else ifeq ($(COST_PRIMITIVE_SCOPE),sp_in)
COST_PRIMITIVE_SCOPE_ID := 3
else ifeq ($(COST_PRIMITIVE_SCOPE),sp_out)
COST_PRIMITIVE_SCOPE_ID := 4
else ifeq ($(COST_PRIMITIVE_SCOPE),cpu_rsp)
COST_PRIMITIVE_SCOPE_ID := 5
else ifeq ($(COST_PRIMITIVE_SCOPE),rsp_compute)
COST_PRIMITIVE_SCOPE_ID := 6
else
$(error unsupported COST_PRIMITIVE_SCOPE=$(COST_PRIMITIVE_SCOPE); expected all, pi_small, pi_large, sp_in, sp_out, cpu_rsp, or rsp_compute)
endif
CALIBRATION_AUTORUN_DELAY_MS ?= 0
COST_KERNEL_ID ?= $(shell python3 derive_rsp_kernel_id.py rsp/rsp_gemv_i4v.S)
ifeq ($(MODEL_RESOURCE_OVERLAP)$(MODEL_COST_PRIMITIVES),11)
ROM_TARGET ?= codesign_calibration
else
ROM_TARGET ?= tensor64_bench
endif
MODEL_PI_CALIBRATION ?= 0
MODEL_PI_RESEARCH ?= 0
MODEL_COUNT_CALIBRATION ?= 0
PI_RESEARCH_SCOPE ?= 0
PI_CALIBRATION_QUIET ?= 1
PI_CALIBRATION_STRESS ?= 0
PI_FRONTIER_MIN_PWD ?= 0
PI_FRONTIER_MIN_PGS ?= 0
PI_FRONTIER_MIN_RLS ?= 0
PI_FRONTIER_MIN_IMPROVEMENT_PPM ?= 1000
MODEL_CODESIGN_PROBES ?= 0
MODEL_CODESIGN_BURNIN ?= 0
MODEL_U23_Q1_PROBE ?= 0
MODEL_SD_ENGRAM_PROBE ?= 0
MODEL_SD_STREAMING_PROBE ?= 0
SD_STREAMING_PROBE_MODE ?= 1
MODEL_ENGRAM_MICROBENCH ?= 0
ifeq ($(MODEL_ENGRAM_MICROBENCH),1)
MODEL_HARDWARE_TELEMETRY := 1
endif
ifeq ($(MODEL_SD_STREAMING_PROBE),1)
MODEL_HARDWARE_TELEMETRY := 1
endif
# Fail closed unless explicit last-readable-LBA and scratch-ROM staging were verified.
SD_PROBE_VERIFIED_LAST_LBA ?= 0
SD_PROBE_ENABLE_CART_STAGING ?= 0
SD_PROBE_ENABLE_PI_STRESS ?= 0
MODEL_TERNARY_RSP_PROBE ?= 0
MODEL_T64_Q1_DECODER ?= 0
Q1_HEADLESS ?= 1
Q1_PROMPT ?= 0
MODEL_LAYER_ARCHETYPES ?= 0
MODEL_GROUPED_STREAM_PROBE ?= 0
MODEL_GROUPED_MEM256 ?= 0
MODEL_GROUPED_PREFETCH_BYTES ?= 2113536
MODEL_GROUPED_PI_SP ?= 0
MODEL_GROUPED_RSP_COMPUTE ?= 0
MODEL_GROUPED_I4_PI ?= 0
# Explicit private trained G3 FP16tile staging, never default/synthetic.
MODEL_GROUPED_TRAINED_I4 ?= 0
MODEL_GROUPED_TRAINED_ASSET_PATH ?=
MODEL_GROUPED_TRAINED_MANIFEST_PATH ?=
MODEL_GROUPED_TRAINED_ASSET_SHA256 ?=
MODEL_RDRAM_TUNING ?= 0
RDRAM_TUNING_DIRECTION ?= -1
RDRAM_TUNING_MAX_STEPS ?= 3
RDRAM_TUNING_REQUIRE_ARM ?= 1
FALCON_STATUS_INDICATOR ?= 1
FALCON_STALL_DIAGNOSTICS ?= 0
FALCON_DEV_RELAUNCH ?= 0
SC64_DEV_RELAUNCH ?= $(FALCON_DEV_RELAUNCH)
ifeq ($(MODEL_ENGRAM_MICROBENCH),1)
SC64_DEV_RELAUNCH = 1
endif
ifeq ($(MODEL_SD_STREAMING_PROBE),1)
SC64_DEV_RELAUNCH = 1
endif
CRASH_RECOVERY_SELFTEST ?= 0
PI_WATCHDOG_SELFTEST ?= 0
FALCON_PI_QUALIFY ?= 0
FALCON_PIN_SLABS ?= $(if $(filter 1,$(MODEL_FALCON_SD_BANK)),6,7)
FALCON_EXTRA ?=
SMOL_MAX_NEW ?= 100
SMOL_PROMPT ?= 1
SMOL_INTERACTIVE ?= 0
SMOL_MAX_CTX ?= 160
SMOL_PROMPT_TRUNC ?= 64
SMOL_PI_LAT ?= -1
SMOL_PI_PWD ?= -1
SMOL_PI_PGS ?= -1
SMOL_PI_RLS ?= -1
BENCH_PI_LAT ?= -1
BENCH_PI_PWD ?= -1
BENCH_PI_PGS ?= -1
BENCH_PI_RLS ?= -1
MODEL_STREAM_PROBE_GENERIC ?= 0
MODEL_INTERACTIVE_UI ?= 0
MODEL_UI_AUTORUN ?= 0
MODEL_TOP_K ?=
MODEL_TEMPERATURE_MILLI ?=
MODEL_SAMPLER_SEED ?=
MODEL_SAMPLER_FLAGS =
ifneq ($(strip $(MODEL_TOP_K)),)
MODEL_SAMPLER_FLAGS += -DT64_MODEL_TOP_K=$(MODEL_TOP_K)
endif
ifneq ($(strip $(MODEL_TEMPERATURE_MILLI)),)
MODEL_SAMPLER_FLAGS += -DT64_MODEL_TEMPERATURE_MILLI=$(MODEL_TEMPERATURE_MILLI)
endif
ifneq ($(strip $(MODEL_SAMPLER_SEED)),)
MODEL_SAMPLER_FLAGS += -DT64_MODEL_SAMPLER_SEED=$(MODEL_SAMPLER_SEED)
endif
ifeq ($(MODEL_INTERACTIVE_UI),1)
ifeq ($(strip $(MODEL_WEIGHTS_FILE)),)
MODEL_WEIGHTS_FILE := results/tensor64-model-hybrid-seed0042-int8-49999872-v2-2026-10-01.bin
endif
ifeq ($(strip $(MODEL_TOKENIZER_FILE)),)
MODEL_TOKENIZER_FILE := ../../data/miniature/data/wikitext103-byte-bpe-8192.json
endif
endif
ifeq ($(MODEL_UI_AUTORUN),1)
ifneq ($(MODEL_INTERACTIVE_UI),1)
$(error MODEL_UI_AUTORUN=1 requires MODEL_INTERACTIVE_UI=1)
endif
endif
ifeq ($(MODEL_SMOL_STREAM_PROBE),1)
ifeq ($(strip $(MODEL_WEIGHTS_FILE)),)
$(error MODEL_SMOL_STREAM_PROBE=1 requires MODEL_WEIGHTS_FILE to select the pinned pack)
endif
endif
ifeq ($(MODEL_SMOL_LAYER_PROBE),1)
ifeq ($(strip $(MODEL_WEIGHTS_FILE)),)
$(error MODEL_SMOL_LAYER_PROBE=1 requires MODEL_WEIGHTS_FILE to select the exported real-tensor pack)
endif
endif
ifeq ($(MODEL_SMOL_BLOCK_PROBE),1)
ifeq ($(strip $(MODEL_WEIGHTS_FILE)),)
$(error MODEL_SMOL_BLOCK_PROBE=1 requires MODEL_WEIGHTS_FILE to select the exported real-block pack)
endif
endif
ifeq ($(MODEL_SMOL_DECODER),1)
ifeq ($(strip $(MODEL_WEIGHTS_FILE)),)
$(error MODEL_SMOL_DECODER=1 requires MODEL_WEIGHTS_FILE to select the T64SMF01 full-model pack)
endif
endif
ifeq ($(MODEL_FALCON_DECODER),1)
ifeq ($(strip $(MODEL_WEIGHTS_FILE)),)
$(error MODEL_FALCON_DECODER=1 requires MODEL_WEIGHTS_FILE to select the T64FHM01 Falcon pack)
endif
endif
ifeq ($(MODEL_FALCON_SD_BANK),1)
ifneq ($(MODEL_FALCON_DECODER),1)
$(error MODEL_FALCON_SD_BANK=1 requires MODEL_FALCON_DECODER=1)
endif
ifeq ($(MODEL_FALCON_SD_PACK_BYTES),0)
$(error MODEL_FALCON_SD_BANK=1 requires MODEL_FALCON_SD_PACK_BYTES)
endif
endif
ifeq ($(MODEL_RESOURCE_OVERLAP),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_RESOURCE_OVERLAP=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
endif
ifeq ($(MODEL_COST_PRIMITIVES),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_COST_PRIMITIVES=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
ifeq ($(strip $(COST_KERNEL_ID)),)
$(error MODEL_COST_PRIMITIVES=1 requires COST_KERNEL_ID)
endif
endif
ifeq ($(MODEL_PI_CALIBRATION),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_PI_CALIBRATION=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
endif
ifeq ($(MODEL_PI_RESEARCH),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_PI_RESEARCH=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
endif
ifeq ($(MODEL_COUNT_CALIBRATION),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_COUNT_CALIBRATION=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
ifneq ($(SC64_DEV_RELAUNCH),1)
$(error MODEL_COUNT_CALIBRATION=1 requires SC64_DEV_RELAUNCH=1)
endif
endif
ifeq ($(MODEL_CODESIGN_PROBES),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_CODESIGN_PROBES=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
endif
ifeq ($(MODEL_CODESIGN_BURNIN),1)
ifneq ($(MODEL_CODESIGN_PROBES),1)
$(error MODEL_CODESIGN_BURNIN=1 requires MODEL_CODESIGN_PROBES=1)
endif
endif
ifeq ($(MODEL_LAYER_ARCHETYPES),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_LAYER_ARCHETYPES=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
endif
ifeq ($(MODEL_GROUPED_STREAM_PROBE),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_GROUPED_STREAM_PROBE=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
endif
ifeq ($(MODEL_GROUPED_TRAINED_I4),1)
ifneq ($(MODEL_GROUPED_STREAM_PROBE),1)
$(error TRAINED_G3 requires explicit grouped PI probe mode)
endif
ifneq ($(MODEL_GROUPED_MEM256),1)
$(error TRAINED_G3 requires 256 hot KV layout instrumentation)
endif
ifneq ($(MODEL_GROUPED_I4_PI),1)
$(error TRAINED_G3 requires production RSP INT4 overlap kernel)
endif
ifeq ($(strip $(MODEL_GROUPED_TRAINED_ASSET_PATH)),)
$(error TRAINED_G3 requires private learned codesign_experts.bin path)
endif
ifeq ($(strip $(MODEL_GROUPED_TRAINED_MANIFEST_PATH)),)
$(error TRAINED_G3 requires independent v2 private bundle manifest)
endif
ifeq ($(strip $(MODEL_GROUPED_TRAINED_ASSET_SHA256)),)
$(error TRAINED_G3 requires explicit expected SHA-256)
endif
endif
ifeq ($(MODEL_GROUPED_RSP_COMPUTE),1)
ifneq ($(MODEL_GROUPED_PI_SP),1)
$(error MODEL_GROUPED_RSP_COMPUTE=1 requires MODEL_GROUPED_PI_SP=1)
endif
endif
ifeq ($(MODEL_RDRAM_TUNING),1)
ifneq ($(MODEL_HARDWARE_TELEMETRY),1)
$(error MODEL_RDRAM_TUNING=1 requires MODEL_HARDWARE_TELEMETRY=1)
endif
endif
# Q1 launches must be attributable to their actual pack and decoder binary.
# Preserve explicitly supplied ROM_BUILD_ID for external HIL orchestration.
ifeq ($(MODEL_T64_Q1_DECODER),1)
ifeq ($(ROM_BUILD_ID),none)
Q1_BUILD_ID_PACK = $(if $(strip $(MODEL_WEIGHTS_FILE)),$(MODEL_WEIGHTS_FILE),$(BUILD_DIR)/fsroot/model_weights.bin)
ROM_BUILD_ID := $(shell python3 derive_q1_rom_build_id.py "$(Q1_BUILD_ID_PACK)" "prompt=$(Q1_PROMPT)" "headless=$(Q1_HEADLESS)" "pi=$(BENCH_PI_LAT),$(BENCH_PI_PWD),$(BENCH_PI_PGS),$(BENCH_PI_RLS)" 2>/dev/null)
ifeq ($(strip $(ROM_BUILD_ID)),)
$(error Q1 build identity needs a readable MODEL_WEIGHTS_FILE or existing build/fsroot/model_weights.bin)
endif
endif
endif

empty :=
space := $(empty) $(empty)

include $(N64_INST)/include/n64.mk
ifeq ($(MODEL_FALCON_W8),1)
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
N64_ROM_SAVETYPE = sram256k
N64_ED64ROMCONFIG = python3 ../../scripts/falcon_w8_romconfig.py
endif

# Explicit W8 SD target; TEST_FS embeds the bank only for Ares (not console).
FALCON_W8_BANK ?= /Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/falcon-w8.bank
FALCON_W8_PACK_BYTES ?= 103345920
FALCON_W8_LBA ?= 10000000
FALCON_W8_TEST_FS ?= 0
FALCON_W8_FULL_PROMPT ?= 0
# The exact pinned W8 bank's longest prompt is 19. Avoid the decoder's
# cap>=24 built-in scratch floor, and keep separate build/ROM outputs.
FALCON_W8_RSP ?= 0
FALCON_W8_TAG ?=
# Bank prefix [0,N) appended to the ROM (cart SDRAM on the SC64) and read by PI DMA; the rest stays on SD.
FALCON_W8_RESIDENT_BYTES ?= 0
FALCON_W8_STAGE ?= 0
FALCON_W8_PREFETCH ?= 1
FALCON_W8_LOOK ?= 13312
FALCON_W8_ASYNC ?= 0
# sched1 only: post-step compact per-layer PI-ready/consumer trace, off unless requested.
FALCON_W8_SCHED_TRACE ?= 0
# sched1 trial: during CPU Mamba hold ready Q and fill released in_proj slot with K.
FALCON_W8_SCHED_EARLY_K ?= 0
FALCON_W8_ROM = $(if $(filter 1,$(FALCON_W8_FULL_PROMPT)),falcon_w8_full_testfs,$(if $(filter 1,$(FALCON_W8_TEST_FS)),falcon_w8_testfs,falcon_w8_sd))$(if $(filter 1,$(FALCON_W8_RSP)),_rsp,)$(FALCON_W8_TAG)
FALCON_W8_PROMPT_CAP = $(if $(filter 1,$(FALCON_W8_FULL_PROMPT)),19,1)
.PHONY: falcon_w8
falcon_w8:
	@if [ "$(FALCON_W8_FULL_PROMPT)" = 1 ] && [ "$(FALCON_W8_TEST_FS)" != 1 ]; then \
		echo "Full-prompt candidate is Ares TestFS only" >&2; exit 2; fi
	$(MAKE) BUILD_DIR=build_$(FALCON_W8_ROM) ROM_TARGET=$(FALCON_W8_ROM) \
		MODEL_FALCON_DECODER=1 MODEL_FALCON_W8=1 MODEL_FALCON_SD_BANK=1 \
		MODEL_FALCON_SD_TEST_FS=$(FALCON_W8_TEST_FS) MODEL_FALCON_SD_BASE_LBA=$(FALCON_W8_LBA) \
		MODEL_FALCON_W8_RSP=$(FALCON_W8_RSP) MODEL_FALCON_SD_PACK_BYTES=$(FALCON_W8_PACK_BYTES) MODEL_WEIGHTS_FILE=$(FALCON_W8_BANK) \
		MODEL_FALCON_RESIDENT_BYTES=$(FALCON_W8_RESIDENT_BYTES) \
		MODEL_FALCON_TOKEN_CRC=1 FALCON_PIN_SLABS=0 SMOL_MAX_NEW=32 SMOL_MAX_CTX=64 \
		SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=$(FALCON_W8_PROMPT_CAP) $(FALCON_W8_ROM).z64

# Distinct TestFS-only diagnostic; do not overwrite or relaunch a retained ROM.
FALCON_W8_RUNTIME_PROMPT ?= 0
.PHONY: falcon_w8_runtime_prompt_testfs
falcon_w8_runtime_prompt_testfs:
	@test -n "$(FALCON_W8_CART_ENCODER)" && test -n "$(FALCON_W8_BANK)"
	$(MAKE) BUILD_DIR=build_falcon_w8_runtime_prompt_testfs ROM_TARGET=falcon_w8_runtime_prompt_testfs \
		FALCON_W8_RUNTIME_PROMPT=1 MODEL_FALCON_DECODER=1 MODEL_FALCON_W8=1 MODEL_FALCON_SD_BANK=1 \
		MODEL_FALCON_SD_TEST_FS=1 MODEL_FALCON_SD_BASE_LBA=10000000 MODEL_FALCON_SD_PACK_BYTES=103345920 \
		MODEL_WEIGHTS_FILE="$(FALCON_W8_BANK)" MODEL_TOKENIZER_FILE="$(FALCON_W8_CART_ENCODER)" \
		MODEL_FALCON_TOKEN_CRC=1 FALCON_PIN_SLABS=0 SMOL_MAX_NEW=32 SMOL_MAX_CTX=64 \
		SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=19 falcon_w8_runtime_prompt_testfs.z64

# Offline candidate only: cart prompt encoded before raw SD takes PI.
# The cadence variant is a separate image with no transport or sampler changes.
FALCON_W8_RUNTIME_RAW_TARGET = $(if $(filter falcon_w8_runtime_prompt_cadence,$@),falcon_w8_runtime_prompt_cadence,falcon_w8_runtime_prompt_raw)
FALCON_W8_CADENCE_FLAG = $(if $(filter falcon_w8_runtime_prompt_cadence,$@),-DT64_FALCON_CADENCE=1,)
.PHONY: falcon_w8_runtime_prompt_raw falcon_w8_runtime_prompt_cadence
falcon_w8_runtime_prompt_raw falcon_w8_runtime_prompt_cadence:
	@test -n "$(FALCON_W8_CART_ENCODER)"
	$(MAKE) BUILD_DIR=build_$(FALCON_W8_RUNTIME_RAW_TARGET) ROM_TARGET=$(FALCON_W8_RUNTIME_RAW_TARGET) \
		FALCON_W8_RUNTIME_PROMPT=1 MODEL_FALCON_DECODER=1 MODEL_FALCON_W8=1 MODEL_FALCON_SD_BANK=1 \
		MODEL_FALCON_SD_TEST_FS=0 MODEL_FALCON_SD_BASE_LBA=10000000 MODEL_FALCON_SD_PACK_BYTES=103345920 \
		MODEL_WEIGHTS_FILE="$(FALCON_W8_BANK)" MODEL_TOKENIZER_FILE="$(FALCON_W8_CART_ENCODER)" MODEL_HARDWARE_TELEMETRY=0 \
		FALCON_EXTRA="$(strip -DT64_FALCON_RING=0 $(FALCON_W8_CADENCE_FLAG))" MODEL_FALCON_TOKEN_CRC=1 FALCON_PIN_SLABS=0 \
		SMOL_MAX_NEW=32 SMOL_MAX_CTX=64 SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=19 $(FALCON_W8_RUNTIME_RAW_TARGET).z64

# Separate offline build for the matched full-prompt raw-SD profile. This
# target does not stage a bank or admit a physical run. The fixed extents
# match falcon_w8/bank-manifest.json and the independent SD verifier.
# falcon_w8_raw_cap1: same raw-SD profile with the prompt cut to its first token
# (Ares cap-1 parity), so the first generated token follows one prefill step.
FALCON_W8_SD_OUTPUT = $(if $(filter falcon_w8_raw_gather,$@),falcon_w8_full_sd_gather,$(if $(filter falcon_w8_raw_cap1,$@),falcon_w8_cap1_sd,falcon_w8_full_sd))$(if $(filter 1,$(FALCON_W8_RSP)),_rsp,)$(FALCON_W8_TAG)
FALCON_W8_SD_CAP = $(if $(filter falcon_w8_raw_cap1,$@),1,19)
.PHONY: falcon_w8_raw_full falcon_w8_raw_gather falcon_w8_raw_cap1
falcon_w8_raw_full falcon_w8_raw_gather falcon_w8_raw_cap1:
	$(MAKE) BUILD_DIR=build_$(FALCON_W8_SD_OUTPUT) ROM_TARGET=$(FALCON_W8_SD_OUTPUT) \
		MODEL_FALCON_DECODER=1 MODEL_FALCON_W8=1 MODEL_FALCON_SD_BANK=1 \
		MODEL_FALCON_SD_TEST_FS=0 MODEL_FALCON_SD_BASE_LBA=$(FALCON_W8_LBA) \
		MODEL_FALCON_W8_RSP=$(FALCON_W8_RSP) MODEL_FALCON_SD_PACK_BYTES=103345920 MODEL_WEIGHTS_FILE="$(FALCON_W8_BANK)" \
		MODEL_FALCON_RESIDENT_BYTES=$(FALCON_W8_RESIDENT_BYTES) \
		FALCON_EXTRA="$(strip $(if $(filter falcon_w8_raw_gather,$@),-DT64_FALCON_W8_EMBED_GATHER=1) $(if $(filter 1,$(FALCON_W8_STAGE)),-DT64_FALCON_SD_STAGE=1 -DSD_STAGE_PREFETCH=$(FALCON_W8_PREFETCH) $(if $(filter 1,$(FALCON_W8_ASYNC)),-DT64_FALCON_SD_ASYNC=1 -DSD_STAGE_LOOK_SECTORS=$(FALCON_W8_LOOK))) $(if $(filter 1,$(FALCON_W8_SCHED_TRACE)),-DT64_FALCON_SCHED_TRACE=1,) $(if $(filter 1,$(FALCON_W8_SCHED_EARLY_K)),-DT64_FALCON_SCHED_EARLY_K=1,))" \
		MODEL_FALCON_STATE_LOAD=$(MODEL_FALCON_STATE_LOAD) MODEL_FALCON_STATE_CRC=$(MODEL_FALCON_STATE_CRC) MODEL_FALCON_STATE_FILE=$(MODEL_FALCON_STATE_FILE) \
		MODEL_FALCON_TOKEN_CRC=1 FALCON_PIN_SLABS=0 SMOL_MAX_NEW=32 SMOL_MAX_CTX=64 \
		SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=$(FALCON_W8_SD_CAP) $(FALCON_W8_SD_OUTPUT).z64

# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

CFLAGS += -DT64_MODEL_PROMPT_FIXTURE=$(MODEL_PROMPT_FIXTURE) \
	-DT64_CAPTURE_FULL_LOGITS=$(MODEL_FULL_LOGITS) \
	-DT64_CAPTURE_FULL_LOGITS_EXTENDED=$(MODEL_FULL_LOGITS_EXTENDED) \
	-DT64_MODEL_LIFECYCLE=$(MODEL_LIFECYCLE) \
	-DT64_MODEL_DECODE_TOKENS=$(MODEL_DECODE_TOKENS) \
	-DT64_MODEL_RSP=$(MODEL_RSP) \
	-DT64_MODEL_RSP_STAGED_NON_READOUT=$(MODEL_RSP_STAGED_NON_READOUT) \
	-DT64_MODEL_RSP_DIRECT_READOUT=$(MODEL_RSP_DIRECT_READOUT) \
	-DT64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS=$(MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS) \
	-DT64_MODEL_PROFILE=$(MODEL_PROFILE) \
	-DT64_MODEL_NUMERIC_TRACE=$(MODEL_NUMERIC_TRACE) \
	-DT64_MODEL_FFN_SUBSTEP_TRACE=$(MODEL_FFN_SUBSTEP_TRACE) \
	-DT64_MODEL_TRACE_ONLY=$(MODEL_TRACE_ONLY) \
	-DT64_MODEL_SMOL_STREAM_PROBE=$(MODEL_SMOL_STREAM_PROBE) \
	-DT64_MODEL_SMOL_LAYER_PROBE=$(MODEL_SMOL_LAYER_PROBE) \
	-DT64_FALCON_LAYER_CRC=$(MODEL_FALCON_LAYER_CRC) \
	-DT64_MODEL_SMOL_BLOCK_PROBE=$(MODEL_SMOL_BLOCK_PROBE) \
	-DT64_MODEL_SMOL_DECODER=$(MODEL_SMOL_DECODER) \
	-DT64_MODEL_FALCON_DECODER=$(MODEL_FALCON_DECODER) -DT64_FALCON_STATUS_INDICATOR=$(FALCON_STATUS_INDICATOR) \
	-DT64_FALCON_SD_BANK=$(MODEL_FALCON_SD_BANK) -DT64_FALCON_SD_BASE_LBA=$(MODEL_FALCON_SD_BASE_LBA) \
	-DT64_FALCON_SD_PACK_BYTES=$(MODEL_FALCON_SD_PACK_BYTES) -DT64_FALCON_SD_TEST_FS=$(MODEL_FALCON_SD_TEST_FS) \
	-DT64_FALCON_RESIDENT_BYTES=$(MODEL_FALCON_RESIDENT_BYTES) \
	-DT64_FALCON_TOKEN_CRC=$(MODEL_FALCON_TOKEN_CRC) \
	-DT64_FALCON_RING=$(if $(filter 1,$(MODEL_FALCON_W8)),0,1) -DT64_FALCON_W8=$(MODEL_FALCON_W8) -DT64_FALCON_W8_RSP=$(MODEL_FALCON_W8_RSP) \
	-DT64_FALCON_STATE_LOAD=$(MODEL_FALCON_STATE_LOAD) -DT64_FALCON_STATE_CRC=$(MODEL_FALCON_STATE_CRC) \
	-DT64_FALCON_STALL_DIAGNOSTICS=$(FALCON_STALL_DIAGNOSTICS) -DT64_FALCON_DEV_RELAUNCH=$(FALCON_DEV_RELAUNCH) \
	-DT64_SC64_DEV_RELAUNCH=$(SC64_DEV_RELAUNCH) \
	-DT64_CRASH_RECOVERY_SELFTEST=$(CRASH_RECOVERY_SELFTEST) \
	-DT64_PI_WATCHDOG_SELFTEST=$(PI_WATCHDOG_SELFTEST) \
	-DT64_FALCON_PI_QUALIFY=$(FALCON_PI_QUALIFY) -DT64_FALCON_PIN_SLABS=$(FALCON_PIN_SLABS) $(FALCON_EXTRA) \
	-DT64_MODEL_HARDWARE_TELEMETRY=$(MODEL_HARDWARE_TELEMETRY) \
	-DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' \
	-DT64_MODEL_RESOURCE_OVERLAP=$(MODEL_RESOURCE_OVERLAP) \
	-DT64_MODEL_COST_PRIMITIVES=$(MODEL_COST_PRIMITIVES) \
	-DT64_COST_PI_MATCHED_SOURCE_MOD64K=$(COST_PI_MATCHED_SOURCE_MOD64K) \
	-DT64_U05_RSP_DIAGNOSTICS=$(U05_RSP_DIAGNOSTICS) \
	-DT64_COST_PRIMITIVE_SCOPE=$(COST_PRIMITIVE_SCOPE_ID) \
	-DT64_CALIBRATION_AUTORUN_DELAY_MS=$(CALIBRATION_AUTORUN_DELAY_MS) \
	-DT64_COST_KERNEL_ID='"$(COST_KERNEL_ID)"' \
	-DT64_MODEL_PI_CALIBRATION=$(MODEL_PI_CALIBRATION) \
	-DT64_MODEL_PI_RESEARCH=$(MODEL_PI_RESEARCH) \
	-DT64_MODEL_COUNT_CALIBRATION=$(MODEL_COUNT_CALIBRATION) \
	-DT64_PI_RESEARCH_SCOPE=$(PI_RESEARCH_SCOPE) \
	-DT64_PI_CALIBRATION_QUIET=$(PI_CALIBRATION_QUIET) \
	-DT64_PI_CALIBRATION_STRESS=$(PI_CALIBRATION_STRESS) \
	-DT64_PI_FRONTIER_MIN_PWD=$(PI_FRONTIER_MIN_PWD) \
	-DT64_PI_FRONTIER_MIN_PGS=$(PI_FRONTIER_MIN_PGS) \
	-DT64_PI_FRONTIER_MIN_RLS=$(PI_FRONTIER_MIN_RLS) \
	-DT64_PI_FRONTIER_MIN_IMPROVEMENT_PPM=$(PI_FRONTIER_MIN_IMPROVEMENT_PPM) \
	-DT64_MODEL_CODESIGN_PROBES=$(MODEL_CODESIGN_PROBES) \
	-DT64_MODEL_CODESIGN_BURNIN=$(MODEL_CODESIGN_BURNIN) \
	-DT64_MODEL_U23_Q1_PROBE=$(MODEL_U23_Q1_PROBE) \
	-DT64_MODEL_SD_ENGRAM_PROBE=$(MODEL_SD_ENGRAM_PROBE) \
	-DT64_MODEL_SD_STREAMING_PROBE=$(MODEL_SD_STREAMING_PROBE) \
	-DT64_SD_STREAMING_PROBE_MODE=$(SD_STREAMING_PROBE_MODE) \
	-DT64_MODEL_ENGRAM_MICROBENCH=$(MODEL_ENGRAM_MICROBENCH) \
	-DT64_SD_PROBE_VERIFIED_LAST_LBA=$(SD_PROBE_VERIFIED_LAST_LBA) \
	-DT64_SD_PROBE_ENABLE_CART_STAGING=$(SD_PROBE_ENABLE_CART_STAGING) \
	-DT64_SD_PROBE_ENABLE_PI_STRESS=$(SD_PROBE_ENABLE_PI_STRESS) \
	-DT64_MODEL_TERNARY_RSP_PROBE=$(MODEL_TERNARY_RSP_PROBE) \
	-DT64_MODEL_T64_Q1_DECODER=$(MODEL_T64_Q1_DECODER) \
	-DT64_Q1_HEADLESS=$(Q1_HEADLESS) \
	-DQ1_PROMPT_INDEX=$(Q1_PROMPT) \
	-DT64_Q1_PROMPT=$(Q1_PROMPT) \
	-DT64_MODEL_LAYER_ARCHETYPES=$(MODEL_LAYER_ARCHETYPES) \
	-DT64_MODEL_GROUPED_STREAM_PROBE=$(MODEL_GROUPED_STREAM_PROBE) \
	-DT64_GROUPED_MEM256=$(MODEL_GROUPED_MEM256) \
	-DT64_GROUPED_PREFETCH_BYTES=$(MODEL_GROUPED_PREFETCH_BYTES) \
	-DT64_GROUPED_PI_SP=$(MODEL_GROUPED_PI_SP) \
	-DT64_GROUPED_RSP_COMPUTE=$(MODEL_GROUPED_RSP_COMPUTE) \
	-DT64_GROUPED_I4_PI=$(MODEL_GROUPED_I4_PI) \
	-DT64_GROUPED_TRAINED_I4=$(MODEL_GROUPED_TRAINED_I4) \
	-DT64_MODEL_RDRAM_TUNING=$(MODEL_RDRAM_TUNING) \
	-DT64_RDRAM_TUNING_DIRECTION=$(RDRAM_TUNING_DIRECTION) \
	-DT64_RDRAM_TUNING_MAX_STEPS=$(RDRAM_TUNING_MAX_STEPS) \
	-DT64_RDRAM_TUNING_REQUIRE_ARM=$(RDRAM_TUNING_REQUIRE_ARM) \
	-DT64_RDRAM_TUNING_ALLOW_WRITES=$(MODEL_RDRAM_TUNING) \
	-DT64_RDRAM_TUNING_ALLOW_ERROR_CLEAR=$(MODEL_RDRAM_TUNING) \
	-DT64_SMOL_MAX_NEW=$(SMOL_MAX_NEW) -DT64_SMOL_PROMPT=$(SMOL_PROMPT) \
	-DT64_SMOL_INTERACTIVE=$(SMOL_INTERACTIVE) -DT64_SMOL_MAX_CTX=$(SMOL_MAX_CTX) \
	-DT64_SMOL_PROMPT_TRUNC=$(SMOL_PROMPT_TRUNC) \
	-DT64_SMOL_PI_LAT=$(SMOL_PI_LAT) -DT64_SMOL_PI_PWD=$(SMOL_PI_PWD) \
	-DT64_SMOL_PI_PGS=$(SMOL_PI_PGS) -DT64_SMOL_PI_RLS=$(SMOL_PI_RLS) \
	-DT64_BENCH_PI_LAT=$(BENCH_PI_LAT) -DT64_BENCH_PI_PWD=$(BENCH_PI_PWD) \
	-DT64_BENCH_PI_PGS=$(BENCH_PI_PGS) -DT64_BENCH_PI_RLS=$(BENCH_PI_RLS) \
	-DT64_MODEL_STREAM_PROBE_GENERIC=$(MODEL_STREAM_PROBE_GENERIC) \
	-DT64_MODEL_INTERACTIVE_UI=$(MODEL_INTERACTIVE_UI) \
	-DT64_MODEL_UI_AUTORUN=$(MODEL_UI_AUTORUN) \
	-DT64_MODEL_NUMERIC_TRACE_POSITION_START=$(MODEL_NUMERIC_TRACE_POSITION_START) \
	-DT64_MODEL_NUMERIC_TRACE_POSITION_END=$(MODEL_NUMERIC_TRACE_POSITION_END) \
	$(MODEL_SAMPLER_FLAGS)

ifeq ($(MODEL_RSP),1)
ifeq ($(MODEL_RSP_STAGED_NON_READOUT)$(MODEL_RSP_DIRECT_READOUT),00)
$(error MODEL_RSP=1 requires a staged or direct RSP route)
endif
endif

ifeq ($(MODEL_RSP_DIRECT_READOUT),1)
ifneq ($(MODEL_RSP),1)
$(error MODEL_RSP_DIRECT_READOUT=1 requires MODEL_RSP=1)
endif
endif

ifeq ($(MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS),1)
ifneq ($(MODEL_RSP_DIRECT_READOUT),1)
$(error MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS=1 requires MODEL_RSP_DIRECT_READOUT=1)
endif
endif

OBJS = \
	$(BUILD_DIR)/bench.o \
	$(BUILD_DIR)/rsp/vec.o \
	$(BUILD_DIR)/rsp/rsp_vec.o \
	$(BUILD_DIR)/rsp/gemv.o \
	$(BUILD_DIR)/rsp/rsp_gemv.o \
	$(BUILD_DIR)/rsp/gemv_i4.o \
	$(BUILD_DIR)/rsp/rsp_gemv_i4.o \
	$(BUILD_DIR)/rsp/rsp_gemv_i4v.o \
	$(BUILD_DIR)/rsp/mamba_scan.o \
	$(BUILD_DIR)/rsp/rsp_mamba_scan.o \
	$(BUILD_DIR)/swiglu.o \
	$(BUILD_DIR)/model_trace.o \
	$(BUILD_DIR)/smol_stream_probe.o \
	$(BUILD_DIR)/model_residency.o \
	$(BUILD_DIR)/model_decoder.o \
	$(BUILD_DIR)/rsp/epilogue_b1.o \
	$(BUILD_DIR)/rsp/rsp_epilogue_b1.o

ifeq ($(MODEL_SMOL_LAYER_PROBE),1)
OBJS += $(BUILD_DIR)/smol_layer_probe.o
endif
ifeq ($(MODEL_SMOL_BLOCK_PROBE),1)
OBJS += $(BUILD_DIR)/smol_block_probe.o
endif
ifeq ($(MODEL_SMOL_DECODER),1)
OBJS += $(BUILD_DIR)/smol_decoder.o
endif
ifeq ($(MODEL_FALCON_DECODER),1)
OBJS += $(BUILD_DIR)/falcon_decoder.o
ifeq ($(MODEL_FALCON_W8),1)
OBJS += $(BUILD_DIR)/falcon_w8_matrix.o
ifeq ($(MODEL_FALCON_W8_RSP),1)
OBJS += $(BUILD_DIR)/rsp/gemv_w8.o $(BUILD_DIR)/rsp/rsp_gemv_w8.o
endif
endif
endif
ifeq ($(FALCON_W8_RUNTIME_PROMPT),1)
ifneq ($(MODEL_FALCON_DECODER)$(MODEL_FALCON_W8)$(MODEL_FALCON_SD_BANK),111)
$(error runtime prompt fixture requires the W8 SD-bank decoder)
endif
ifeq ($(strip $(MODEL_TOKENIZER_FILE)),)
$(error runtime prompt fixture requires the pinned cart encoder asset)
endif
CFLAGS += -DT64_FALCON_W8_RUNTIME_PROMPT=1 -Ig3_champ16k_runtime_v1
OBJS += $(BUILD_DIR)/w8_prompt_pi.o $(BUILD_DIR)/fw8_cart_reader.o \
        $(BUILD_DIR)/fw8_text.o $(BUILD_DIR)/fw8_text_encode.o $(BUILD_DIR)/fw8_cart_bpe.o
$(BUILD_DIR)/w8_prompt_pi.o: falcon_w8/runtime_prompt_pi.c falcon_w8/runtime_prompt_pi.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/fw8_cart_reader.o: g3_champ16k_runtime_v1/visitor_cart_reader.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/fw8_%.o: ../../codesign/rdram_placer/falcon_w8_%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
endif

OBJS += $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
ifeq ($(MODEL_HARDWARE_TELEMETRY),1)
OBJS += $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/pi_calibration.o
ifeq ($(MODEL_COST_PRIMITIVES),1)
ifeq ($(COST_PRIMITIVE_SCOPE),rsp_compute)
OBJS += $(BUILD_DIR)/rsp/gemv_i4v_probe.o $(BUILD_DIR)/rsp/rsp_gemv_i4v_probe.o
endif
endif
ifeq ($(MODEL_CODESIGN_PROBES),1)
OBJS += $(BUILD_DIR)/codesign_probe.o
endif
ifeq ($(MODEL_TERNARY_RSP_PROBE),1)
OBJS += $(BUILD_DIR)/ternary_rsp_probe.o $(BUILD_DIR)/rsp/rsp_ternary_decode_probe.o
endif
ifeq ($(MODEL_U23_Q1_PROBE),1)
OBJS += $(BUILD_DIR)/u23_q1_probe.o
endif
ifeq ($(MODEL_SD_ENGRAM_PROBE),1)
OBJS += $(BUILD_DIR)/sd_engram_probe.o
endif
ifeq ($(MODEL_SD_STREAMING_PROBE),1)
OBJS += $(BUILD_DIR)/sd_streaming_probe.o $(BUILD_DIR)/rsp/gemv_i4v_probe.o $(BUILD_DIR)/rsp/rsp_gemv_i4v_probe.o
endif
ifeq ($(MODEL_ENGRAM_MICROBENCH),1)
OBJS += $(BUILD_DIR)/engram_microbench.o $(BUILD_DIR)/engram_reference.o
endif
ifeq ($(MODEL_T64_Q1_DECODER),1)
OBJS += $(BUILD_DIR)/t64_q1_decoder.o $(BUILD_DIR)/t64_arena.o
endif
ifeq ($(MODEL_LAYER_ARCHETYPES),1)
OBJS += $(BUILD_DIR)/layer_archetype_probe.o
endif
ifeq ($(MODEL_GROUPED_STREAM_PROBE),1)
OBJS += $(BUILD_DIR)/grouped_stream_probe.o
ifeq ($(MODEL_GROUPED_TRAINED_I4),1)
OBJS += $(BUILD_DIR)/g3_int4_tile_decode.o
endif
endif
ifeq ($(MODEL_RDRAM_TUNING),1)
OBJS += $(BUILD_DIR)/rdram_integrated_probe.o $(BUILD_DIR)/rdram_tuning.o
endif
N64_ROM_TITLE = "T64 Hardware Telemetry"
endif
ifeq ($(TEST_RSP_EPILOGUE_B1),1)
OBJS += $(BUILD_DIR)/test_rsp_epilogue_b1.o
CFLAGS += -DT64_TEST_RSP_EPILOGUE_B1=1
endif

BUILD_CONFIG_STAMP := $(BUILD_DIR)/.tensor64-build-config

export T64_BUILD_CONFIG_CFLAGS = $(CFLAGS)
export T64_BUILD_CONFIG_ROM_TITLE = $(N64_ROM_TITLE)
export T64_BUILD_CONFIG_PI_BLOB_BYTES = $(PI_BLOB_BYTES)
export T64_BUILD_CONFIG_MODEL_TRACE_FILE = $(MODEL_TRACE_FILE)
export T64_BUILD_CONFIG_MODEL_WEIGHTS_FILE = $(MODEL_WEIGHTS_FILE)
export T64_BUILD_CONFIG_MODEL_TOKENIZER_FILE = $(MODEL_TOKENIZER_FILE)
export T64_BUILD_CONFIG_FALCON_EXTRA = $(FALCON_EXTRA)
export T64_BUILD_CONFIG_ROM_BUILD_ID = $(ROM_BUILD_ID)

.PHONY: FORCE
FORCE:

$(BUILD_CONFIG_STAMP): write_build_config_stamp.py FORCE
	@python3 write_build_config_stamp.py "$@"

$(OBJS): $(BUILD_CONFIG_STAMP)

ifeq ($(MODEL_INTERACTIVE_UI),1)
all: prompt_demo
prompt_demo: $(ROM_TARGET).z64
	cp "$<" tensor64_prompt_demo.z64
else ifeq ($(MODEL_COUNT_CALIBRATION),1)
all: count_calibration_rom
.PHONY: count_calibration_rom
count_calibration_rom: $(ROM_TARGET).z64
	cp "$<" count_calibration.z64
	python3 patch_telemetry_rom_header.py count_calibration.z64
else ifeq ($(MODEL_PI_RESEARCH),1)
all: pi_research_rom
.PHONY: pi_research_rom
pi_research_rom: $(ROM_TARGET).z64
	cp "$<" pi_research.z64
	python3 patch_telemetry_rom_header.py pi_research.z64
else ifeq ($(MODEL_PI_CALIBRATION),1)
all: pi_calibration_rom
.PHONY: pi_calibration_rom
pi_calibration_rom: $(ROM_TARGET).z64
	cp "$<" pi_calibration.z64
	python3 patch_telemetry_rom_header.py pi_calibration.z64
else ifeq ($(MODEL_CODESIGN_PROBES),1)
all: codesign_probe_rom
.PHONY: codesign_probe_rom
codesign_probe_rom: $(ROM_TARGET).z64
	cp "$<" codesign_probes.z64
	python3 patch_telemetry_rom_header.py codesign_probes.z64
else ifeq ($(MODEL_U23_Q1_PROBE),1)
all: u23_q1_probe_rom
.PHONY: u23_q1_probe_rom
u23_q1_probe_rom: $(ROM_TARGET).z64
	cp "$<" u23_q1_probe.z64
	python3 patch_telemetry_rom_header.py u23_q1_probe.z64
else ifeq ($(MODEL_SD_ENGRAM_PROBE),1)
all: sd_engram_probe_rom
.PHONY: sd_engram_probe_rom
sd_engram_probe_rom: $(ROM_TARGET).z64
	cp "$<" sd_engram_probe.z64
	python3 patch_telemetry_rom_header.py sd_engram_probe.z64
else ifeq ($(MODEL_SD_STREAMING_PROBE),1)
all: sd_streaming_probe_rom
.PHONY: sd_streaming_probe_rom
sd_streaming_probe_rom: $(ROM_TARGET).z64
	cp "$<" sd_streaming_probe.z64
	python3 patch_telemetry_rom_header.py sd_streaming_probe.z64
else ifeq ($(MODEL_ENGRAM_MICROBENCH),1)
all: engram_microbench_rom
.PHONY: engram_microbench_rom
engram_microbench_rom: $(ROM_TARGET).z64
	if [ "$<" != "engram_microbench.z64" ]; then cp "$<" engram_microbench.z64; fi
	python3 patch_telemetry_rom_header.py engram_microbench.z64
else ifeq ($(MODEL_T64_Q1_DECODER),1)
all: t64_q1_decoder_rom
.PHONY: t64_q1_decoder_rom
t64_q1_decoder_rom: $(ROM_TARGET).z64
	if [ "$<" != "t64_q1.z64" ]; then cp "$<" t64_q1.z64; fi
	python3 patch_telemetry_rom_header.py t64_q1.z64
else ifeq ($(MODEL_LAYER_ARCHETYPES),1)
all: layer_archetype_rom
.PHONY: layer_archetype_rom
layer_archetype_rom: $(ROM_TARGET).z64
	cp "$<" layer_archetypes.z64
	python3 patch_telemetry_rom_header.py layer_archetypes.z64
else ifeq ($(MODEL_RDRAM_TUNING),1)
all: rdram_tuning_rom
.PHONY: rdram_tuning_rom
rdram_tuning_rom: $(ROM_TARGET).z64
	cp "$<" rdram_tuning.z64
	python3 patch_telemetry_rom_header.py rdram_tuning.z64
else ifeq ($(MODEL_RESOURCE_OVERLAP)$(MODEL_COST_PRIMITIVES),11)
all: codesign_calibration_rom
.PHONY: codesign_calibration_rom
codesign_calibration_rom: $(ROM_TARGET).z64
	python3 patch_telemetry_rom_header.py "$<"
else ifeq ($(MODEL_RESOURCE_OVERLAP),1)
all: resource_overlap_rom
.PHONY: resource_overlap_rom
resource_overlap_rom: $(ROM_TARGET).z64
	cp "$<" resource_overlap.z64
	python3 patch_telemetry_rom_header.py resource_overlap.z64
else ifeq ($(MODEL_COST_PRIMITIVES),1)
all: cost_primitives_rom
.PHONY: cost_primitives_rom
cost_primitives_rom: $(ROM_TARGET).z64
	cp "$<" cost_primitives.z64
	python3 patch_telemetry_rom_header.py cost_primitives.z64
else ifeq ($(MODEL_HARDWARE_TELEMETRY),1)
all: hardware_telemetry_rom
.PHONY: hardware_telemetry_rom
hardware_telemetry_rom: $(ROM_TARGET).z64
	cp "$<" hardware_telemetry.z64
	python3 patch_telemetry_rom_header.py hardware_telemetry.z64
else
all: $(ROM_TARGET).z64
endif

$(ROM_TARGET).z64: N64_ROM_TITLE = "Tensor64 Bench"
ifeq ($(MODEL_INTERACTIVE_UI),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "Tensor64 Prompt Demo"
endif
$(ROM_TARGET).z64: $(BUILD_DIR)/$(ROM_TARGET).dfs $(BUILD_CONFIG_STAMP)

ifeq ($(MODEL_SMOL_STREAM_PROBE),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Smol Stream"
endif

ifeq ($(MODEL_SMOL_BLOCK_PROBE),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Smol Block"
endif

ifeq ($(MODEL_SMOL_DECODER),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 SmolLM2 Decoder"
endif

ifeq ($(MODEL_FALCON_DECODER),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Falcon-H1 Decoder"
endif

ifeq ($(MODEL_T64_Q1_DECODER),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64-Q1 Decoder"
endif
ifeq ($(MODEL_HARDWARE_TELEMETRY),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 HW Telemetry"
endif
ifeq ($(MODEL_RESOURCE_OVERLAP),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Resource Overlap"
endif
ifeq ($(MODEL_COST_PRIMITIVES),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Cost Primitives"
endif
ifeq ($(MODEL_PI_CALIBRATION),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 PI Calibration"
endif
ifeq ($(MODEL_PI_RESEARCH),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 PI Research"
endif
ifeq ($(MODEL_COUNT_CALIBRATION),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Count Cal"
endif
ifeq ($(MODEL_CODESIGN_PROBES),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 CoDesign Probes"
endif
ifeq ($(MODEL_LAYER_ARCHETYPES),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Layer Archetypes"
endif
ifeq ($(MODEL_GROUPED_STREAM_PROBE),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Grouped PI G3"
endif
ifeq ($(MODEL_RDRAM_TUNING),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 RI Latency"
endif
ifeq ($(MODEL_ENGRAM_MICROBENCH),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 Engram Bench"
endif
ifeq ($(MODEL_SD_STREAMING_PROBE),1)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 SD Stream Probe"
endif

ifeq ($(MODEL_RESOURCE_OVERLAP)$(MODEL_COST_PRIMITIVES),11)
$(ROM_TARGET).z64: N64_ROM_TITLE = "T64 CoDesign Cal"
endif

$(BUILD_DIR)/$(ROM_TARGET).elf: $(OBJS) $(BUILD_CONFIG_STAMP)

PI_BLOB_BYTES ?= 1048576
ifeq ($(MODEL_PI_CALIBRATION),1)
PI_BLOB_BYTES := 4194304
endif
ifeq ($(MODEL_SD_STREAMING_PROBE),1)
PI_BLOB_BYTES := 4259840
endif

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(BUILD_DIR)/fsroot/pi_blob.bin $(BUILD_CONFIG_STAMP)

ifneq ($(filter 1,$(MODEL_CODESIGN_PROBES) $(MODEL_LAYER_ARCHETYPES) $(MODEL_GROUPED_STREAM_PROBE)),)
CODESIGN_EXPERT_ASSET = $(BUILD_DIR)/fsroot/codesign_experts.bin
ifeq ($(MODEL_GROUPED_TRAINED_I4),1)
# A new private, SHA-verified group pack replaces synthetic bytes ONLY in
# explicit trained mode. The default PI regression asset stays unchanged.
TRAINED_G3_ASSET_DEP = $(subst $(space),\$(space),$(strip $(MODEL_GROUPED_TRAINED_ASSET_PATH)))
TRAINED_G3_MANIFEST_DEP = $(subst $(space),\$(space),$(strip $(MODEL_GROUPED_TRAINED_MANIFEST_PATH)))
$(CODESIGN_EXPERT_ASSET): $(TRAINED_G3_ASSET_DEP) $(TRAINED_G3_MANIFEST_DEP) ../../scripts/copy_real_g3_trained_asset.py $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	python3 ../../scripts/copy_real_g3_trained_asset.py --asset "$(MODEL_GROUPED_TRAINED_ASSET_PATH)" --manifest "$(MODEL_GROUPED_TRAINED_MANIFEST_PATH)" --expected-sha256 "$(MODEL_GROUPED_TRAINED_ASSET_SHA256)" --dest "$@"
else
$(CODESIGN_EXPERT_ASSET): gen_pi_payload.py $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	python3 $< $@ --size $(if $(filter 1,$(MODEL_GROUPED_STREAM_PROBE)),16777216,8388608)
endif
$(BUILD_DIR)/$(ROM_TARGET).dfs: $(CODESIGN_EXPERT_ASSET)
endif

ifneq ($(strip $(MODEL_TRACE_FILE)),)
MODEL_TRACE_ASSET = $(BUILD_DIR)/fsroot/model_traces.bin
MODEL_TRACE_FILE_DEP = $(subst $(space),\$(space),$(strip $(MODEL_TRACE_FILE)))

$(MODEL_TRACE_ASSET): $(MODEL_TRACE_FILE_DEP) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	cp "$(MODEL_TRACE_FILE)" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(MODEL_TRACE_ASSET)
endif

ifneq ($(strip $(MODEL_WEIGHTS_FILE)),)
MODEL_WEIGHTS_ASSET = $(BUILD_DIR)/fsroot/model_weights.bin
MODEL_WEIGHTS_FILE_DEP = $(subst $(space),\$(space),$(strip $(MODEL_WEIGHTS_FILE)))

ifneq ($(MODEL_FALCON_SD_BANK),1)
$(MODEL_WEIGHTS_ASSET): $(MODEL_WEIGHTS_FILE_DEP) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	cp "$(MODEL_WEIGHTS_FILE)" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(MODEL_WEIGHTS_ASSET)
else ifeq ($(MODEL_FALCON_SD_TEST_FS),1)
$(MODEL_WEIGHTS_ASSET): $(MODEL_WEIGHTS_FILE_DEP) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	cp "$(MODEL_WEIGHTS_FILE)" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(MODEL_WEIGHTS_ASSET)
endif
endif

ifneq ($(MODEL_FALCON_RESIDENT_BYTES),0)
# DFS orders files by name: keep the large resident bank last so every other asset sits below it
# and the whole image stays under the SC64 USB-debug window at SDRAM 0x3800000-0x3900000.
FALCON_RESIDENT_ASSET = $(BUILD_DIR)/fsroot/zz_falcon_resident.bin
FALCON_RESIDENT_BANK_DEP = $(subst $(space),\$(space),$(strip $(MODEL_WEIGHTS_FILE)))

$(FALCON_RESIDENT_ASSET): $(FALCON_RESIDENT_BANK_DEP) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	head -c $(MODEL_FALCON_RESIDENT_BYTES) "$(MODEL_WEIGHTS_FILE)" > "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(FALCON_RESIDENT_ASSET)
endif

ifneq ($(strip $(MODEL_FALCON_STATE_FILE)),)
FALCON_STATE_ASSET = $(BUILD_DIR)/fsroot/falcon_state.bin

$(FALCON_STATE_ASSET): $(MODEL_FALCON_STATE_FILE) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	cp "$<" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(FALCON_STATE_ASSET)
endif

ifeq ($(findstring T64_FALCON_VOCAB_SHORTLIST=1,$(FALCON_EXTRA)),T64_FALCON_VOCAB_SHORTLIST=1)
SHORTLIST_INV_ASSET = $(BUILD_DIR)/fsroot/falcon_vocab_inv_perm.bin

$(SHORTLIST_INV_ASSET): ../../data/falcon_vocab_inv_perm_be.bin $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	cp "$<" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(SHORTLIST_INV_ASSET)
endif

ifeq ($(findstring T64_FALCON_RSP_EPI_B1=1,$(FALCON_EXTRA)),T64_FALCON_RSP_EPI_B1=1)
ifeq ($(findstring T64_FALCON_VOCAB_SHORTLIST=1,$(FALCON_EXTRA)),T64_FALCON_VOCAB_SHORTLIST=1)
B1_EXP_SRC ?= ../../data/falcon-h1-tiny-90m-g64-perm-b1-q14-exp.bin
else
B1_EXP_SRC ?= ../../data/falcon-h1-tiny-90m-g64-b1-q14-exp.bin
endif
B1_EXP_ASSET = $(BUILD_DIR)/fsroot/falcon_b1_q14_exp.bin

$(B1_EXP_ASSET): $(B1_EXP_SRC) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	cp "$<" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(B1_EXP_ASSET)
endif

ifneq ($(strip $(MODEL_TOKENIZER_FILE)),)
MODEL_TOKENIZER_ASSET = $(BUILD_DIR)/fsroot/model_tokenizer.bin
MODEL_TOKENIZER_FILE_DEP = $(subst $(space),\$(space),$(strip $(MODEL_TOKENIZER_FILE)))

ifeq ($(FALCON_W8_RUNTIME_PROMPT),1)
$(MODEL_TOKENIZER_ASSET): $(MODEL_TOKENIZER_FILE_DEP) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	python3 -c 'from pathlib import Path; import hashlib,sys; b=Path(sys.argv[1]).read_bytes(); assert len(b)==1506868 and hashlib.sha256(b).hexdigest()=="07c11b0b33d01e3e8649998f977b5e2d24ad16e71366a3c3f68ec72cfa304bd9", "Falcon encoder SHA/length mismatch"; Path(sys.argv[2]).write_bytes(b)' "$(MODEL_TOKENIZER_FILE)" "$@"
else
$(MODEL_TOKENIZER_ASSET): generate_tokenizer_asset.py $(MODEL_TOKENIZER_FILE_DEP) $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	python3 $< "$(MODEL_TOKENIZER_FILE)" "$@"
endif

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(MODEL_TOKENIZER_ASSET)
endif

$(BUILD_DIR)/fsroot/pi_blob.bin: gen_pi_payload.py $(BUILD_CONFIG_STAMP)
	mkdir -p $(dir $@)
	python3 $< $@ --size $(PI_BLOB_BYTES)

clean:
	rm -rf $(BUILD_DIR) $(ROM_TARGET).z64 tensor64_bench.z64 codesign_calibration.z64 tensor64_prompt_demo.z64

.PHONY: all clean prompt_demo

$(BUILD_DIR)/t64_status.o: common/t64_status.c common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
