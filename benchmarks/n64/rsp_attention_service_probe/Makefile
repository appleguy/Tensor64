N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 G3 Unpack"
CFLAGS += -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
UCODES = rsp_attn_control rsp_attn_ka rsp_attn_ko rsp_attn_out256 rsp_attn_out512 rsp_attn_chunk
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
.PHONY: all
all: rsp_attention_service_probe.z64
rsp_attention_service_probe.z64: $(BUILD_DIR)/rsp_attention_service_probe.elf
$(BUILD_DIR)/rsp_attention_service_probe.elf: $(OBJS)
$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES))): $(addsuffix .S,$(UCODES))
$(addsuffix .S,$(UCODES)): generate.py extract.py ../kernels/rsp_attention_kv.S
	python3 generate.py
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<