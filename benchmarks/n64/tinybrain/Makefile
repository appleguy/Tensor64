.DEFAULT_GOAL := all

# The development target drives the same planner entry as build_stream.py.
# Explicit SDK targets below remain available for the independent controls.
PYTHON ?= python3
T64_DEV := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../tinybrain_staged_native/planner_build.py)
T64_SEARCH ?= $(dir $(T64_DEV))development/v6/tinybrain-search.json
T64_CONTROL := $(dir $(T64_DEV))development/v6/control.json
PLAN_FLAGS = $(if $(filter 1,$(T64_OBSERVE)),--observe,$(if $(filter 0,$(T64_OBSERVE)),--no-observe)) $(if $(filter 1,$(T64_SPLIT_CACHE)),--planned-split-cache) $(if $(filter 1,$(T64_OPERATOR_COSTS)),--operator-costs)
CONTROL_FLAGS = $(if $(T64_PLAN),,$(if $(filter ordinary,$(T64_SD_PROFILE)),--bundle "$(T64_CONTROL)"))
PLAN_FLAGS += $(if $(filter 1,$(T64_SD_EXPOSURE)),--sd-exposure) $(if $(filter 1,$(T64_CONTROLLER_COSTS)),--controller-costs)
PLAN_FLAGS += $(if $(T64_ROUTE_CPU),--route-cpu "$(T64_ROUTE_CPU)")
.PHONY: all planned check-plan replan scout-plan solve-link finish
all: planned
REPLAN_FLAGS = $(strip $(filter 0,$(T64_OBSERVE)) $(filter 1,$(T64_SPLIT_CACHE)) $(T64_RING_ISSUE) $(T64_Q4S) $(T64_HEAD_STRIP) $(T64_ISSUE_MODEL) $(filter 1,$(T64_OPERATOR_COSTS)) $(T64_STEP5_BANK) $(T64_STEP5_OFFSET))
REPLAN_FLAGS += $(filter 1,$(T64_SD_EXPOSURE) $(T64_CONTROLLER_COSTS)) $(T64_ROUTE_CPU) $(T64_WORKLOAD) $(T64_BINDING)
ORDINARY_OVERRIDES = $(T64_PLAN) $(T64_BINDING) $(T64_SEED) $(T64_SD_PROFILE) $(T64_OBSERVE) $(if $(filter-out file,$(origin T64_SEARCH)),search) $(filter-out $(T64_WORKLOAD),$(REPLAN_FLAGS))
ORDINARY_RUN = $(PYTHON) -B "$(dir $(T64_DEV))planner_development.py" $(if $(T64_PLAN_OUT),--plan-out "$(abspath $(T64_PLAN_OUT))") $(if $(T64_OUTPUT),--output "$(T64_OUTPUT)") $(if $(T64_FINAL_MAP),--final-map "$(abspath $(T64_FINAL_MAP))")
ifeq ($(strip $(ORDINARY_OVERRIDES)),)
planned:
	$(ORDINARY_RUN) $(if $(T64_WORKLOAD),--workload "$(abspath $(T64_WORKLOAD))")
else ifneq ($(if $(T64_PLAN),,$(strip $(REPLAN_FLAGS))),)
# A change to the generated code can move the program and landing addresses.
planned:
	$(MAKE) solve-link T64_PLAN_OUT="$(if $(T64_PLAN_OUT),$(abspath $(T64_PLAN_OUT)),$(CURDIR)/build/plan-$$(date +%Y%m%d-%H%M%S)-$$$$)"
else
planned:
	$(PYTHON) -B "$(T64_DEV)" $(CONTROL_FLAGS) $(PLAN_FLAGS) $(if $(T64_OUTPUT),--output "$(T64_OUTPUT)") $(if $(T64_FINAL_MAP),--final-map "$(T64_FINAL_MAP)")
endif
finish:
	$(ORDINARY_RUN) --finish $(if $(T64_REUSE_OFFERS),--reuse-offers "$(abspath $(T64_REUSE_OFFERS))")
check-plan:
	$(PYTHON) -B "$(T64_DEV)" $(CONTROL_FLAGS) $(PLAN_FLAGS) --check
replan:
	$(PYTHON) -B "$(T64_DEV)" $(PLAN_FLAGS) --produce "$(T64_SEARCH)" --plan-out "$(T64_PLAN_OUT)" $(if $(T64_LINK),--link "$(T64_LINK)" $(if $(T64_HEAD_STRIP),--head-strip "$(T64_HEAD_STRIP)")) $(if $(T64_RING_ISSUE),--ring-issue "$(T64_RING_ISSUE)") $(if $(T64_Q4S),--q4s-backing "$(T64_Q4S)") $(if $(T64_SD_PROFILE),--sd-profile "$(T64_SD_PROFILE)") $(if $(T64_ISSUE_MODEL),--issue-model "$(T64_ISSUE_MODEL)") --check
scout-plan:
	$(PYTHON) -B "$(T64_DEV)" $(CONTROL_FLAGS) $(PLAN_FLAGS) --scout "$(T64_LINK)" $(if $(T64_HEAD_STRIP),--head-strip "$(T64_HEAD_STRIP)") $(if $(T64_OUTPUT),--output "$(T64_OUTPUT)")
SCOUT_HEAD = $(if $(strip $(REPLAN_FLAGS)),$(T64_HEAD_STRIP),auto)
solve-link:
	@test -n "$(T64_PLAN_OUT)" || { echo "Set T64_PLAN_OUT to a new directory"; exit 1; }
	mkdir -p "$(dir $(abspath $(T64_PLAN_OUT)))"
	mkdir "$(T64_PLAN_OUT)"
ifeq ($(strip $(T64_SEED)),)
	$(MAKE) replan T64_LINK= $(if $(T64_SEED_OFFSET),T64_STEP5_OFFSET="$(T64_SEED_OFFSET)") T64_PLAN_OUT="$(abspath $(T64_PLAN_OUT))/seed"
endif
	$(MAKE) scout-plan T64_PLAN="$(if $(T64_SEED),$(abspath $(T64_SEED)),$(abspath $(T64_PLAN_OUT))/seed/bundle.json)" T64_HEAD_STRIP="$(SCOUT_HEAD)" T64_LINK="$(abspath $(T64_PLAN_OUT))/link.nm" T64_OUTPUT=
	$(MAKE) replan T64_LINK="$(abspath $(T64_PLAN_OUT))/link.nm" T64_HEAD_STRIP="$(SCOUT_HEAD)" T64_PLAN_OUT="$(abspath $(T64_PLAN_OUT))/solve"
	$(MAKE) planned T64_PLAN="$(abspath $(T64_PLAN_OUT))/solve/bundle.json" T64_FINAL_MAP="$(abspath $(T64_PLAN_OUT))/final.nm"

ifneq ($(strip $(filter-out all planned check-plan replan scout-plan solve-link finish,$(MAKECMDGOALS))),)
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
V8_MODEL_PATH ?= /T64/TB360V8.GGUF

include $(N64_INST)/include/n64.mk

include $(SOURCE_DIR)/../pi_pwd0.mk

N64_ROM_TITLE = "TinyBrainBot v6"
N64_ROM_ELFCOMPRESS = 0
N64_CFLAGS += -O3 -fno-fast-math -ffp-contract=off
CPPFLAGS += -I$(CORE_DIR) -DTB_N64 -DTB_CONTEXT=$(TB_CONTEXT)
Q8_FLAGS = '-DTB_MODEL_PATH="$(MODEL_PATH)"'
ifneq ($(strip $(MODEL_CONFIG)),)
Q8_FLAGS += '-DTB_MODEL_CONFIG="$(abspath $(MODEL_CONFIG))"'
SCALAR_AUX := $(BUILD_DIR)/scalar_aux.o
PWD0_REQUIRE_ARM := 1
ifeq ($(MODEL_SD_LIST),1)
Q8_FLAGS += -DTB_MODEL_SD_LIST
endif
ifeq ($(MODEL_RSP_Q8),1)
Q8_FLAGS += -DTB_MODEL_RSP_Q8
SCALAR_RSP := $(BUILD_DIR)/rsp_q8_matvec.o $(BUILD_DIR)/q8_matvec.o
ifeq ($(MODEL_RSP_Q8_BANDS),1)
Q8_FLAGS += -DTB_MODEL_RSP_Q8_BANDS -DTB_MODEL_Q8_ALPHA_LIMIT=$(MODEL_Q8_ALPHA_LIMIT) -DTB_MODEL_FILE_BYTES=$(MODEL_Q8_FILE_BYTES)
ifeq ($(MODEL_RSP_Q8_AUDIT),1)
Q8_FLAGS += -DTB_MODEL_RSP_Q8_AUDIT
endif
SCALAR_RSP += $(BUILD_DIR)/q8_band_ucode.o $(BUILD_DIR)/q8_band.o
ifneq ($(strip $(MODEL_RSP_Q8_MATRIX_ROOT)),)
Q8_FLAGS += -DTB_MODEL_RSP_Q8_MATRIX
ifeq ($(MODEL_RSP_Q8_PIECES),1)
Q8_FLAGS += -DTB_MODEL_RSP_Q8_PIECES
ifeq ($(MODEL_KEEP_260),1)
Q8_FLAGS += -DTB_MODEL_KEEP_260
ifeq ($(MODEL_Q8_TEST_PI_IDLE),1)
Q8_FLAGS += -DTB_MODEL_Q8_TEST_PI_IDLE
endif
ifeq ($(MODEL_Q8_REUSE),1)
Q8_FLAGS += -DTB_MODEL_Q8_REUSE
endif
ifeq ($(MODEL_SD_AHEAD_260),1)
Q8_FLAGS += -DTB_MODEL_SD_AHEAD_260
ifeq ($(MODEL_SD_LEAN_260),1)
Q8_FLAGS += -DTB_MODEL_SD_LEAN_260
endif
endif
endif
endif
SCALAR_RSP += $(BUILD_DIR)/q8_matrix_ucode.o $(BUILD_DIR)/q8_matrix_guest.o
endif
ifneq ($(strip $(MODEL_RSP_Q8_SCAN_ROOT)),)
Q8_FLAGS += -DTB_MODEL_RSP_Q8_SCAN -DTB_WORD_SCAN_COLS=$(MODEL_RSP_Q8_SCAN_COLS) -DTB_WORD_SCAN_ROWS=$(MODEL_RSP_Q8_SCAN_ROWS)
SCALAR_RSP += $(BUILD_DIR)/q8_word_scan_ucode.o $(BUILD_DIR)/q8_word_scan.o
# Experimental compact scan: cache-line ownership warnings remain open.
ifneq ($(strip $(MODEL_Q8_SCAN_COMPACT_ASM)),)
Q8_TWO_STEP_ROOT := $(abspath $(SOURCE_DIR)/../../../codesign/kernels/two_step)
Q8_FLAGS += -DTB_Q8_SCAN_COMPACT -iquote "$(Q8_TWO_STEP_ROOT)"
SCALAR_RSP += $(BUILD_DIR)/two_step.o
ifneq ($(strip $(MODEL_Q8_SCAN_RESCORE_ASM)),)
Q8_FLAGS += -DTB_Q8_SCAN_RESCORE -iquote "$(dir $(MODEL_Q8_SCAN_RESCORE_ASM))"
endif
endif
endif
endif
endif
endif
ifneq ($(strip $(MODEL_PROMPT)),)
Q8_FLAGS += '-DTB_MODEL_PROMPT_HEADER="$(abspath $(MODEL_PROMPT))"'
endif
ifeq ($(MODEL_LAST_PROMPT_ROWS),1)
Q8_FLAGS += -DTB_LAST_PROMPT_ROWS
endif
ifeq ($(MODEL_DEFER_REPORTS),1)
Q8_FLAGS += -DTB_DEFER_REPORTS
endif
ifeq ($(MODEL_INCREMENTAL_REPLY),1)
Q8_FLAGS += -DTB_INCREMENTAL_REPLY
endif
ifeq ($(MODEL_Q8_PIPELINE),1)
Q8_FLAGS += -DTB_Q8_PIPELINE
ifneq ($(strip $(MODEL_SD_AHEAD_PAGES)),)
Q8_FLAGS += -DTB_SD_AHEAD_PAGES=$(MODEL_SD_AHEAD_PAGES)
endif
ifneq ($(strip $(MODEL_Q8_LANDINGS)),)
Q8_FLAGS += -DTB_Q8_LANDINGS=$(MODEL_Q8_LANDINGS)
ifeq ($(MODEL_Q8_COMPACT_LANDINGS),1)
Q8_FLAGS += -DTB_Q8_COMPACT_LANDINGS
endif
ifeq ($(MODEL_Q8_ASYNC_EXTRAS),1)
Q8_FLAGS += -DTB_Q8_ASYNC_EXTRAS
ifeq ($(MODEL_Q8_ASYNC_INPUT),1)
Q8_FLAGS += -DTB_Q8_ASYNC_INPUT
ifeq ($(MODEL_Q8_ASYNC_NORM),1)
Q8_FLAGS += -DTB_Q8_ASYNC_NORM
endif
ifeq ($(MODEL_Q8_PI_CHAIN),1)
Q8_FLAGS += -DTB_Q8_PI_CHAIN
endif
ifeq ($(MODEL_Q8_MATRIX_CHAIN),1)
Q8_FLAGS += -DTB_Q8_MATRIX_CHAIN
endif
# Experimental cross-matrix chain: cache-line ownership warnings remain open.
ifeq ($(MODEL_Q8_CROSS_CHAIN),1)
Q8_FLAGS += -DTB_Q8_CROSS_CHAIN
endif
ifeq ($(MODEL_Q8_REQUIRED_TIMING),1)
Q8_FLAGS += -DTB_Q8_REQUIRED_TIMING
endif
ifeq ($(MODEL_Q8_SCAN_GATHER_TIMING),1)
Q8_FLAGS += -DTB_Q8_SCAN_GATHER_TIMING
endif
ifeq ($(MODEL_Q8_SERVICE_RSP),1)
Q8_FLAGS += -DTB_Q8_SERVICE_RSP
endif
endif
ifeq ($(MODEL_Q8_ICACHE_LAYOUT),1)
Q8_FLAGS += -DTB_Q8_ICACHE_LAYOUT
endif
endif
endif
endif
ifeq ($(MODEL_GATE_UP_PREFETCH),1)
Q8_FLAGS += -DTB_GATE_UP_PREFETCH
endif
ifneq ($(filter 1,$(MODEL_ROUTER_RSP_260) $(MODEL_ROUTER_TRACE_260)),)
Q8_FLAGS += -DTB_MODEL_ROUTER_TRACE_260
endif
ifeq ($(MODEL_ROUTER_RSP_260),1)
Q8_FLAGS += -DTB_MODEL_ROUTER_RSP_260
SCALAR_RSP += $(BUILD_DIR)/tb260_router.o $(BUILD_DIR)/tb260_router_assets.o
TB260_ROUTER_GEN := $(abspath $(SOURCE_DIR)/../../../codesign/kernels/router.py)
$(BUILD_DIR)/rsp_tb260_router.S: $(TB260_ROUTER_GEN) $(SOURCE_DIR)/../tinybrain_staged_native/router_stage.S
	@mkdir -p $(dir $@)
	$(PYTHON) -B -c 'import sys; sys.path.insert(0, sys.argv[1]); from router import source; print(source(512, 36))' "$(dir $(TB260_ROUTER_GEN))" > $@

$(BUILD_DIR)/rsp_tb260_router.elf: $(BUILD_DIR)/rsp_tb260_router.S
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -o $@ $<

$(BUILD_DIR)/rsp_tb260_router.bin: $(BUILD_DIR)/rsp_tb260_router.elf
	$(N64_OBJCOPY) -O binary -j .text $< $@

$(BUILD_DIR)/tb260_router_assets.o: $(SOURCE_DIR)/tb260_router_assets.S $(BUILD_DIR)/rsp_tb260_router.bin router-packets.bin
	$(CC) -c $(ASFLAGS) -Wa,-I,$(BUILD_DIR) -o $@ $<

$(BUILD_DIR)/tb260_router.o: $(SOURCE_DIR)/tb260_router.c $(SOURCE_DIR)/tb260_router.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -c $< -o $@
endif

V8_FLAGS = -DTB_V8 '-DTB_MODEL_PATH="$(V8_MODEL_PATH)"'

# Never share a size- or layout-dependent object with the Q8 control.
V8_OBJS = $(addprefix $(BUILD_DIR)/v8_,main.o sd_reader.o tinybrain.o vocab.o)
$(BUILD_DIR)/tinybrain_v8.elf: $(V8_OBJS)
$(BUILD_DIR)/v8_main.o: $(SOURCE_DIR)/main.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/prompts.h
$(BUILD_DIR)/v8_sd_reader.o: $(SOURCE_DIR)/sd_reader.c $(SOURCE_DIR)/sd_reader.h $(SOURCE_DIR)/sectors.h $(SOURCE_DIR)/v8_image_c.h
$(BUILD_DIR)/v8_tinybrain.o: $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/vocab.h \
                            $(CORE_DIR)/v8_blocks.h $(CORE_DIR)/v8_affine.h $(CORE_DIR)/v6_fp16_attention.h \
                            $(CORE_DIR)/v8_value_stripe32.h
$(BUILD_DIR)/v8_vocab.o: $(CORE_DIR)/vocab.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/vocab.h
$(V8_OBJS):
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(V8_FLAGS) -c $< -o $@

$(BUILD_DIR)/tinybrain.elf: $(addprefix $(BUILD_DIR)/,main.o sd_reader.o tinybrain.o vocab.o) $(SCALAR_AUX) $(SCALAR_RSP)
$(BUILD_DIR)/headcache.elf: $(addprefix $(BUILD_DIR)/,main_cache.o sd_reader.o headcache.o vocab.o)

T64_ICACHE_CHECK := $(abspath $(SOURCE_DIR)/../../../codesign/simulate/cache_clash.py)
tinybrain.z64 tinybrain_v8.z64 headcache.z64: %.z64: $(BUILD_DIR)/%.icache
$(BUILD_DIR)/%.icache: $(BUILD_DIR)/%.elf $(T64_ICACHE_CHECK) $(SOURCE_DIR)/Makefile
	@"$(N64_OBJDUMP)" -d --no-show-raw-insn "$<" > "$(@:.icache=.dis)"
	@$(PYTHON) -B -c 'import runpy, sys; sys.exit(2 if runpy.run_path(sys.argv[1])["main"](sys.argv[2]) else 0)' \
	    "$(T64_ICACHE_CHECK)" "$(@:.icache=.dis)" > "$@" || { \
	    result=$$?; [ "$$result" -eq 2 ] || exit "$$result"; \
	    echo "WARNING: potential N64 instruction-cache clashes in $<. See $@" >&2; }

$(BUILD_DIR)/rsp_q8_matvec.o: $(SOURCE_DIR)/../v6_value_rsp/rsp.S

$(BUILD_DIR)/q8_matvec.o: $(SOURCE_DIR)/../v6_value_rsp/q8_matvec.c $(SOURCE_DIR)/../v6_value_rsp/q8_matvec.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

Q8_BAND_GEN := $(abspath $(SOURCE_DIR)/../../../codesign/kernels/q8_band.py)
Q8_BAND_SOURCE := $(SOURCE_DIR)/../tinybrain_packed_kernels/value_rsp.S
Q8_BAND_IMAGES := $(addprefix $(BUILD_DIR)/rsp_q8_band,$(addsuffix .bin,256 384 512 640 768))

$(BUILD_DIR)/rsp_q8_band%.S: $(Q8_BAND_GEN) $(Q8_BAND_SOURCE)
	@mkdir -p $(dir $@)
	$(PYTHON) -B -c 'import sys; sys.path.insert(0, sys.argv[1]); from q8_band import source; print(source(int(sys.argv[2]), whole=True))' "$(dir $(Q8_BAND_GEN))" "$*" > $@

$(Q8_BAND_IMAGES:.bin=.elf): $(BUILD_DIR)/rsp_q8_band%.elf: $(BUILD_DIR)/rsp_q8_band%.S
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -o $@ $<

$(BUILD_DIR)/rsp_q8_band%.bin: $(BUILD_DIR)/rsp_q8_band%.elf
	$(N64_OBJCOPY) -O binary -j .text $< $@

.SECONDARY: $(Q8_BAND_IMAGES:.bin=.S) $(Q8_BAND_IMAGES:.bin=.elf)

$(BUILD_DIR)/q8_band_ucode.o: $(SOURCE_DIR)/../v6_value_rsp/q8_band_ucode.S $(Q8_BAND_IMAGES)
	$(CC) -c $(ASFLAGS) -Wa,-I,$(BUILD_DIR) -o $@ $<

$(BUILD_DIR)/q8_band.o: $(SOURCE_DIR)/../v6_value_rsp/q8_band.c $(SOURCE_DIR)/../v6_value_rsp/q8_band.h $(SOURCE_DIR)/../v6_value_rsp/q8_matvec.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -c $< -o $@

ifneq ($(strip $(MODEL_RSP_Q8_MATRIX_ROOT)),)
Q8_MATRIX_ROOT := $(abspath $(MODEL_RSP_Q8_MATRIX_ROOT))
$(BUILD_DIR)/rsp_q8_matrix.S: $(Q8_MATRIX_ROOT)/launch.py $(Q8_MATRIX_ROOT)/launch.S.in $(Q8_BAND_GEN)
	@mkdir -p $(dir $@)
	$(PYTHON) -B $< 512 16 16 > $@

$(BUILD_DIR)/rsp_q8_matrix.elf: $(BUILD_DIR)/rsp_q8_matrix.S
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -o $@ $<

$(BUILD_DIR)/rsp_q8_matrix.bin: $(BUILD_DIR)/rsp_q8_matrix.elf
	$(N64_OBJCOPY) -O binary -j .text $< $@

Q8_MATRIX_IMAGE := $(BUILD_DIR)/rsp_q8_matrix.bin
ifneq ($(strip $(MODEL_RSP_Q8_MATRIX_IMAGE)),)
Q8_MATRIX_IMAGE := $(abspath $(MODEL_RSP_Q8_MATRIX_IMAGE))
endif
$(BUILD_DIR)/q8_matrix_ucode.o: $(SOURCE_DIR)/../v6_value_rsp/q8_matrix_ucode.S $(Q8_MATRIX_IMAGE)
	@mkdir -p $(dir $@)
	$(CC) -c $(ASFLAGS) '-DTB_Q8_MATRIX_IMAGE="$(abspath $(Q8_MATRIX_IMAGE))"' -o $@ $<

$(BUILD_DIR)/q8_matrix_guest.o: $(SOURCE_DIR)/../v6_value_rsp/q8_matrix_guest.c $(SOURCE_DIR)/../v6_value_rsp/q8_matrix_guest.h $(Q8_MATRIX_ROOT)/matrix.h $(Q8_MATRIX_ROOT)/prepare.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -iquote "$(Q8_MATRIX_ROOT)" -c $< -o $@
endif

ifneq ($(strip $(MODEL_RSP_Q8_SCAN_ROOT)),)
Q8_SCAN_ROOT := $(abspath $(MODEL_RSP_Q8_SCAN_ROOT))
Q8_SCAN_IMAGES := $(addprefix $(BUILD_DIR)/rsp_scan_,q8n.bin q8.bin)

$(BUILD_DIR)/rsp_scan_%.S: $(Q8_SCAN_ROOT)/build.py $(Q8_SCAN_ROOT)/scan.S $(Q8_SCAN_ROOT)/narrow.inc
	@mkdir -p $(dir $@)
	$(PYTHON) -B $< $* "$(MODEL_RSP_Q8_SCAN_COLS)" "$(MODEL_RSP_Q8_SCAN_ROWS)" > $@

$(Q8_SCAN_IMAGES:.bin=.elf): $(BUILD_DIR)/rsp_scan_%.elf: $(BUILD_DIR)/rsp_scan_%.S
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -o $@ $<

$(BUILD_DIR)/rsp_scan_%.bin: $(BUILD_DIR)/rsp_scan_%.elf
	$(N64_OBJCOPY) -O binary -j .text $< $@

.SECONDARY: $(Q8_SCAN_IMAGES:.bin=.S) $(Q8_SCAN_IMAGES:.bin=.elf)

$(BUILD_DIR)/q8_word_scan_ucode.o: $(SOURCE_DIR)/../v6_value_rsp/q8_word_scan_ucode.S $(Q8_SCAN_IMAGES)
	$(CC) -c $(ASFLAGS) $(Q8_FLAGS) -Wa,-I,$(BUILD_DIR) -o $@ $<

ifneq ($(strip $(MODEL_Q8_SCAN_COMPACT_ASM)),)
$(BUILD_DIR)/q8_word_scan_ucode.o: $(BUILD_DIR)/rsp_scan_compact.bin
$(BUILD_DIR)/rsp_scan_compact.elf: $(MODEL_Q8_SCAN_COMPACT_ASM)
	@mkdir -p $(dir $@)
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -o $@ $<
$(BUILD_DIR)/rsp_scan_compact.bin: $(BUILD_DIR)/rsp_scan_compact.elf
	$(N64_OBJCOPY) -O binary -j .text $< $@
ifneq ($(strip $(MODEL_Q8_SCAN_RESCORE_ASM)),)
$(BUILD_DIR)/q8_word_scan_ucode.o: $(BUILD_DIR)/rsp_scan_rescore.bin
$(BUILD_DIR)/rsp_scan_rescore.elf: $(MODEL_Q8_SCAN_RESCORE_ASM)
	@mkdir -p $(dir $@)
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -o $@ $<
$(BUILD_DIR)/rsp_scan_rescore.bin: $(BUILD_DIR)/rsp_scan_rescore.elf
	$(N64_OBJCOPY) -O binary -j .text $< $@
endif
$(BUILD_DIR)/two_step.o: $(Q8_TWO_STEP_ROOT)/two_step.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -c $< -o $@
endif

$(BUILD_DIR)/q8_word_scan.o: $(SOURCE_DIR)/../v6_value_rsp/q8_word_scan.c $(SOURCE_DIR)/../v6_value_rsp/q8_word_scan.h $(Q8_SCAN_ROOT)/inputs.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -iquote "$(Q8_SCAN_ROOT)" -c $< -o $@
endif

$(BUILD_DIR)/scalar_aux.o: $(SOURCE_DIR)/../sc64aux.c $(SOURCE_DIR)/../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/main_cache.o: $(SOURCE_DIR)/main.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/prompts.h
$(BUILD_DIR)/headcache.o: $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/vocab.h
$(BUILD_DIR)/main_cache.o $(BUILD_DIR)/headcache.o:
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -DTB_HEAD_CACHE -c $< -o $@

$(BUILD_DIR)/main.o: $(SOURCE_DIR)/main.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/prompts.h $(MODEL_PROMPT) $(MODEL_CONFIG)
$(BUILD_DIR)/sd_reader.o: $(SOURCE_DIR)/sd_reader.c $(SOURCE_DIR)/sd_reader.h $(SOURCE_DIR)/sectors.h $(SOURCE_DIR)/v8_image_c.h $(if $(filter 1,$(MODEL_KEEP_260)),$(SOURCE_DIR)/tb260-kept.h)
$(BUILD_DIR)/tinybrain.o: $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h
$(BUILD_DIR)/vocab.o: $(CORE_DIR)/vocab.c $(CORE_DIR)/tinybrain.h
$(BUILD_DIR)/coretest.elf: $(BUILD_DIR)/coretest.o $(BUILD_DIR)/vocab.o
$(BUILD_DIR)/coretest.o: $(CORE_DIR)/test_core.c $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/vocab.h $(CORE_DIR)/prompts.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DTB_N64_TEST -c $< -o $@

$(addprefix $(BUILD_DIR)/,main.o sd_reader.o tinybrain.o vocab.o):
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -c $< -o $@

.DELETE_ON_ERROR:
-include $(wildcard $(BUILD_DIR)/*.d)
endif
