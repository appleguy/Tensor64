ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
ifneq ($(words $(strip $(BANK_LBA)) $(strip $(BANK_BYTES)) $(strip $(BANK_SHA256))),3)
$(error BANK_LBA, BANK_BYTES and BANK_SHA256 are required)
endif
N64_ROM_TITLE = "T64 Falcon SD verify"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
VERIFY_SOURCE_REV ?= $(shell git -C $(PROJECT_ROOT) rev-parse --short=8 HEAD 2>/dev/null || printf unknown)
CFLAGS += -DT64_BUILD_SHA=\"$(VERIFY_SOURCE_REV)\" \
	-I$(PROJECT_ROOT)/benchmarks/n64 -I$(PROJECT_ROOT)/experiments/neural_composer/n64 \
	-O2 -fno-fast-math \
	-DBANK_LBA=$(BANK_LBA) -DBANK_BYTES=$(BANK_BYTES) -DBANK_SHA256='"$(BANK_SHA256)"'
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sha256.o $(BUILD_DIR)/sc64aux.o \
	$(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
CONFIG_STAMP = $(BUILD_DIR)/.verify-bank-config
.DELETE_ON_ERROR:
.PHONY: all FORCE
all: falcon_sd_verify.z64
FORCE:
# Record the values used; this stamp is not sufficient to trigger an
# incremental relink on make 3.81 when two builds occur in the same second.
$(CONFIG_STAMP): FORCE
	@mkdir -p $(dir $@)
	@set -eu; \
		printf '%s\n' "$(BANK_LBA)" "$(BANK_BYTES)" | awk '!/^[1-9][0-9]*$$/ { exit 1 }'; \
		printf '%s\n' "$(BANK_SHA256)" | grep -Eq '^[0-9a-f]{64}$$'; \
		tmp=$$(mktemp "$@.XXXXXX"); trap 'rm -f "$$tmp"' EXIT; \
		printf '%s\n' "$(BANK_LBA)" "$(BANK_BYTES)" "$(BANK_SHA256)" "$(VERIFY_SOURCE_REV)" > "$$tmp"; \
		if ! cmp -s "$$tmp" "$@"; then mv -f "$$tmp" "$@"; fi
falcon_sd_verify.z64: $(BUILD_DIR)/falcon_sd_verify.elf FORCE
$(BUILD_DIR)/falcon_sd_verify.elf: $(OBJS) FORCE
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sha256.o: $(PROJECT_ROOT)/experiments/neural_composer/n64/sha256.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
# Small verifier: compile and repack all stages for every invocation.
# A stale success would point the physical runner at the wrong extent.
$(OBJS): $(CONFIG_STAMP) FORCE
-include $(wildcard $(BUILD_DIR)/*.d)
