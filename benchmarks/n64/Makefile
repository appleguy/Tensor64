ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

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
MODEL_INTERACTIVE_UI ?= 0
MODEL_UI_AUTORUN ?= 0
ifeq ($(MODEL_INTERACTIVE_UI),1)
ifeq ($(strip $(MODEL_WEIGHTS_FILE)),)
MODEL_WEIGHTS_FILE := results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin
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
empty :=
space := $(empty) $(empty)

include $(N64_INST)/include/n64.mk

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
	-DT64_MODEL_INTERACTIVE_UI=$(MODEL_INTERACTIVE_UI) \
	-DT64_MODEL_UI_AUTORUN=$(MODEL_UI_AUTORUN) \
	-DT64_MODEL_NUMERIC_TRACE_POSITION_START=$(MODEL_NUMERIC_TRACE_POSITION_START) \
	-DT64_MODEL_NUMERIC_TRACE_POSITION_END=$(MODEL_NUMERIC_TRACE_POSITION_END)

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
	$(BUILD_DIR)/swiglu.o \
	$(BUILD_DIR)/model_trace.o \
	$(BUILD_DIR)/model_residency.o \
	$(BUILD_DIR)/model_decoder.o

ifeq ($(MODEL_INTERACTIVE_UI),1)
all: prompt_demo
prompt_demo: tensor64_bench.z64
	cp "$<" tensor64_prompt_demo.z64
else
all: tensor64_bench.z64
endif

tensor64_bench.z64: N64_ROM_TITLE = "Tensor64 Bench"
ifeq ($(MODEL_INTERACTIVE_UI),1)
tensor64_bench.z64: N64_ROM_TITLE = "Tensor64 Prompt Demo"
endif
tensor64_bench.z64: $(BUILD_DIR)/tensor64_bench.dfs

$(BUILD_DIR)/tensor64_bench.elf: $(OBJS)

$(BUILD_DIR)/tensor64_bench.dfs: $(BUILD_DIR)/fsroot/pi_blob.bin

ifneq ($(strip $(MODEL_TRACE_FILE)),)
MODEL_TRACE_ASSET = $(BUILD_DIR)/fsroot/model_traces.bin
MODEL_TRACE_FILE_DEP = $(subst $(space),\$(space),$(strip $(MODEL_TRACE_FILE)))

$(MODEL_TRACE_ASSET): $(MODEL_TRACE_FILE_DEP)
	mkdir -p $(dir $@)
	cp "$(MODEL_TRACE_FILE)" "$@"

$(BUILD_DIR)/tensor64_bench.dfs: $(MODEL_TRACE_ASSET)
endif

ifneq ($(strip $(MODEL_WEIGHTS_FILE)),)
MODEL_WEIGHTS_ASSET = $(BUILD_DIR)/fsroot/model_weights.bin
MODEL_WEIGHTS_FILE_DEP = $(subst $(space),\$(space),$(strip $(MODEL_WEIGHTS_FILE)))

$(MODEL_WEIGHTS_ASSET): $(MODEL_WEIGHTS_FILE_DEP)
	mkdir -p $(dir $@)
	cp "$(MODEL_WEIGHTS_FILE)" "$@"

$(BUILD_DIR)/tensor64_bench.dfs: $(MODEL_WEIGHTS_ASSET)
endif

ifneq ($(strip $(MODEL_TOKENIZER_FILE)),)
MODEL_TOKENIZER_ASSET = $(BUILD_DIR)/fsroot/model_tokenizer.bin
MODEL_TOKENIZER_FILE_DEP = $(subst $(space),\$(space),$(strip $(MODEL_TOKENIZER_FILE)))

$(MODEL_TOKENIZER_ASSET): generate_tokenizer_asset.py $(MODEL_TOKENIZER_FILE_DEP)
	mkdir -p $(dir $@)
	python3 $< "$(MODEL_TOKENIZER_FILE)" "$@"

$(BUILD_DIR)/tensor64_bench.dfs: $(MODEL_TOKENIZER_ASSET)
endif

$(BUILD_DIR)/fsroot/pi_blob.bin: gen_pi_payload.py
	mkdir -p $(dir $@)
	python3 $< $@ --size 1048576

clean:
	rm -rf $(BUILD_DIR) tensor64_bench.z64 tensor64_prompt_demo.z64

.PHONY: all clean prompt_demo
-include $(wildcard $(BUILD_DIR)/*.d)
