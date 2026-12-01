# RSP W8 GEMV variant execution test (Ares only). Host toolchain, no console.
# VARIANT=control|w8x64|w8x128 selects which libdragon RSPQ overlay is embedded.
BUILD_DIR = build
include $(N64_INST)/include/n64.mk

VARIANT ?= control
ifeq ($(VARIANT),control)
DEFS       = -DVARIANT_CONTROL
UCODE_OBJS = $(BUILD_DIR)/rsp/rsp_gemv_w8.o
endif
ifeq ($(VARIANT),foldfix)
DEFS       = -DVARIANT_FOLDFIX
UCODE_OBJS = $(BUILD_DIR)/rsp/rsp_gemv_w8_foldfix.o
endif
ifeq ($(VARIANT),ctrlscalar)
DEFS       = -DVARIANT_CTRLSCALAR
UCODE_OBJS = $(BUILD_DIR)/rsp/rsp_gemv_w8_scalar.o
endif
ifeq ($(VARIANT),w8x64)
DEFS       = -DVARIANT_W8X64
UCODE_OBJS = $(BUILD_DIR)/rsp/rsp_gemv_w8_16x64.o
endif
ifeq ($(VARIANT),w8x128)
DEFS       = -DVARIANT_W8X128
UCODE_OBJS = $(BUILD_DIR)/rsp/rsp_gemv_w8_8x128.o
endif

CFLAGS += $(DEFS)

all: rspares.z64
$(BUILD_DIR)/rspares.elf: $(BUILD_DIR)/main.o $(UCODE_OBJS)
