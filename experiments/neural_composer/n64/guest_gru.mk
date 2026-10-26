N64_INST ?= /Users/tech/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := guest
N64_ROM_TITLE = "Tensor64 Composer GRU64 Fixed Point"
N64_ROM_ELFCOMPRESS = 0

NC_MODEL_C ?=
NC_VECTORS_C ?=
ifeq ($(strip $(NC_MODEL_C)),)
$(error NC_MODEL_C must point to the private generated model_export.c)
endif
ifeq ($(strip $(NC_VECTORS_C)),)
$(error NC_VECTORS_C must point to private guest_vectors.c)
endif

SOURCE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
BUILD_DIR ?= $(CURDIR)/build/guest_gru64
TARGET := neural_composer_gru64
ROOT := $(abspath $(SOURCE_DIR)/../../..)
CFLAGS += -O2 -I$(SOURCE_DIR) -I$(ROOT)/benchmarks/n64 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f

OBJECTS = $(BUILD_DIR)/guest_gru_main.o $(BUILD_DIR)/fixedpoint_gru.o \
    $(BUILD_DIR)/fixedpoint_math.o $(BUILD_DIR)/sha256.o $(BUILD_DIR)/rsp_i8.o \
    $(BUILD_DIR)/rsp_i8_ref.o $(BUILD_DIR)/rsp_gemv_i8.o \
    $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o \
    $(BUILD_DIR)/model_export.o $(BUILD_DIR)/guest_vectors.o

.PHONY: guest
guest: $(TARGET).z64

$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS)

$(BUILD_DIR)/guest_gru_main.o: $(SOURCE_DIR)/guest_gru_main.c $(SOURCE_DIR)/fixedpoint_gru.h $(SOURCE_DIR)/rsp_i8.h
$(BUILD_DIR)/fixedpoint_gru.o: $(SOURCE_DIR)/fixedpoint_gru.c $(SOURCE_DIR)/fixedpoint_gru.h $(SOURCE_DIR)/rsp_i8.h
$(BUILD_DIR)/fixedpoint_math.o: $(SOURCE_DIR)/fixedpoint_math.c $(SOURCE_DIR)/fixedpoint_gru.h
$(BUILD_DIR)/sha256.o: $(SOURCE_DIR)/sha256.c $(SOURCE_DIR)/sha256.h
$(BUILD_DIR)/rsp_i8.o: $(SOURCE_DIR)/rsp_i8.c $(SOURCE_DIR)/rsp_i8.h
$(BUILD_DIR)/rsp_i8_ref.o: $(SOURCE_DIR)/rsp_i8_ref.c $(SOURCE_DIR)/rsp_i8.h
$(BUILD_DIR)/rsp_gemv_i8.o: $(SOURCE_DIR)/rsp_gemv_i8.S

$(BUILD_DIR)/crash_recovery.o: $(ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/model_export.o: $(NC_MODEL_C) $(SOURCE_DIR)/fixedpoint_gru.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $(NC_MODEL_C) -o $@
$(BUILD_DIR)/guest_vectors.o: $(NC_VECTORS_C) $(SOURCE_DIR)/fixedpoint_gru.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $(NC_VECTORS_C) -o $@
