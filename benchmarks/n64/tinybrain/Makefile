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
endif
endif
ifneq ($(strip $(MODEL_PROMPT)),)
Q8_FLAGS += '-DTB_MODEL_PROMPT_HEADER="$(abspath $(MODEL_PROMPT))"'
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

$(BUILD_DIR)/rsp_q8_matvec.o: $(SOURCE_DIR)/../v6_value_rsp/rsp.S

$(BUILD_DIR)/q8_matvec.o: $(SOURCE_DIR)/../v6_value_rsp/q8_matvec.c $(SOURCE_DIR)/../v6_value_rsp/q8_matvec.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/scalar_aux.o: $(SOURCE_DIR)/../sc64aux.c $(SOURCE_DIR)/../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/main_cache.o: $(SOURCE_DIR)/main.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/prompts.h
$(BUILD_DIR)/headcache.o: $(CORE_DIR)/tinybrain.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/vocab.h
$(BUILD_DIR)/main_cache.o $(BUILD_DIR)/headcache.o:
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(Q8_FLAGS) -DTB_HEAD_CACHE -c $< -o $@

$(BUILD_DIR)/main.o: $(SOURCE_DIR)/main.c $(CORE_DIR)/tinybrain.h $(CORE_DIR)/prompts.h
$(BUILD_DIR)/sd_reader.o: $(SOURCE_DIR)/sd_reader.c $(SOURCE_DIR)/sd_reader.h $(SOURCE_DIR)/sectors.h $(SOURCE_DIR)/v8_image_c.h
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
