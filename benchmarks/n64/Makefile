ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR = build
SOURCE_DIR = .
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_ELFCOMPRESS = 0
MODEL_TRACE_FILE ?=
MODEL_WEIGHTS_FILE ?=
MODEL_PROMPT_FIXTURE ?= 3
MODEL_FULL_LOGITS ?= 0
MODEL_LIFECYCLE ?= 0
MODEL_DECODE_TOKENS ?= 100
MODEL_RSP ?= 0
MODEL_RSP_STAGED_NON_READOUT ?= $(MODEL_RSP)
MODEL_RSP_DIRECT_READOUT ?= 0
MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS ?= 0
MODEL_PROFILE ?= 0
empty :=
space := $(empty) $(empty)

include $(N64_INST)/include/n64.mk

CFLAGS += -DT64_MODEL_PROMPT_FIXTURE=$(MODEL_PROMPT_FIXTURE) \
	-DT64_CAPTURE_FULL_LOGITS=$(MODEL_FULL_LOGITS) \
	-DT64_MODEL_LIFECYCLE=$(MODEL_LIFECYCLE) \
	-DT64_MODEL_DECODE_TOKENS=$(MODEL_DECODE_TOKENS) \
	-DT64_MODEL_RSP=$(MODEL_RSP) \
	-DT64_MODEL_RSP_STAGED_NON_READOUT=$(MODEL_RSP_STAGED_NON_READOUT) \
	-DT64_MODEL_RSP_DIRECT_READOUT=$(MODEL_RSP_DIRECT_READOUT) \
	-DT64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS=$(MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS) \
	-DT64_MODEL_PROFILE=$(MODEL_PROFILE)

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

all: tensor64_bench.z64

tensor64_bench.z64: N64_ROM_TITLE = "Tensor64 Bench"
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

$(BUILD_DIR)/fsroot/pi_blob.bin: gen_pi_payload.py
	mkdir -p $(dir $@)
	python3 $< $@ --size 1048576

clean:
	rm -rf $(BUILD_DIR) tensor64_bench.z64

.PHONY: all clean
-include $(wildcard $(BUILD_DIR)/*.d)
