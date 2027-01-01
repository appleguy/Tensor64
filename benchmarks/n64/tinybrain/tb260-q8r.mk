# Build the console-scored packed 260M matrix and word-scan ROM from a fresh
# output directory: make -f /path/to/tb260-q8r.mk N64_INST=/path/to/libdragon tinybrain.z64
TB260_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
MODEL_CONFIG := $(TB260_DIR)/../../../codesign/model_describe/generated/tinybrainbot-260m-a35m-think-Q8_0.h
MODEL_PROMPT := $(TB260_DIR)/tb260-q8r-prompt.h
MODEL_PATH := /T64/TB260Q8R.GGUF
MODEL_SD_LIST := 1
ifeq ($(MODEL_KEEP_260),1)
MODEL_RSP_Q8_PIECES := 1
endif
MODEL_RSP_Q8 := 1
MODEL_RSP_Q8_BANDS := 1
MODEL_Q8_ALPHA_LIMIT := 20039
MODEL_Q8_FILE_BYTES := 298196480
MODEL_RSP_Q8_MATRIX_ROOT := $(TB260_DIR)/../matrix_launch
MODEL_RSP_Q8_SCAN_ROOT := $(TB260_DIR)/../word_scan
MODEL_RSP_Q8_SCAN_COLS := 512
MODEL_RSP_Q8_SCAN_ROWS := 32000

include $(TB260_DIR)/Makefile
