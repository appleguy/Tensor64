N64_INST ?= /Users/tech/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR ?= /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -I. -I.. -I$(BUILD_DIR)/generated -O2 -Wall -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 G3 Paging AB"
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
PRODUCTION := ../g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S
CFLAGS += -DG3_SOURCE_SHA=\"$(shell shasum -a 256 $(PRODUCTION) | cut -c1-8)\"
RSPFLAGS := -march=mips1 -mabi=32 -Wa,--fatal-warnings -I. -I$(BUILD_DIR) -I$(N64_INST)/mips64-elf/include -nostdlib -nostartfiles -Wl,-Tpages.ld
COMMON := $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/oracle.o
ROMS := $(BUILD_DIR)/g3_generic.z64 $(BUILD_DIR)/g3_paged.z64
.PHONY: all test host-test
all: $(ROMS)
$(ROMS): %.z64: %.elf
	$(N64_SYM) $< $<.sym
	cp $< $<.stripped
	$(N64_STRIP) -s $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@.building.z64 --align 256 $<.stripped --align 8 $<.sym --align 8
	printf 'NZL' | dd of=$@.building.z64 bs=1 seek=59 conv=notrunc 2>/dev/null
	mv $@.building.z64 $@
$(BUILD_DIR)/g3_generic.elf: $(BUILD_DIR)/generic.o $(COMMON)
$(BUILD_DIR)/g3_paged.elf: $(BUILD_DIR)/paged.o $(COMMON)
$(BUILD_DIR)/generic.o: main.c abi.h $(BUILD_DIR)/generated/.stamp Makefile
	$(CC) $(CFLAGS) -DG3_PAGED=0 -c $< -o $@
$(BUILD_DIR)/paged.o: main.c abi.h $(BUILD_DIR)/generated/.stamp Makefile
	$(CC) $(CFLAGS) -DG3_PAGED=1 -c $< -o $@
$(BUILD_DIR)/pages.inc: gen/main.go $(PRODUCTION)
	@mkdir -p $(BUILD_DIR)
	GO111MODULE=off go run ./gen -source $(PRODUCTION) -out $@
$(BUILD_DIR)/pages.elf: rsp_kernel.S abi.h pages.ld $(BUILD_DIR)/pages.inc
	$(N64_CC) $(RSPFLAGS) -Wl,-Map=$(BUILD_DIR)/pages.map -o $@ rsp_kernel.S
	$(N64_OBJDUMP) -d $@ > $(BUILD_DIR)/pages.disasm
	$(N64_SIZE) -A $@
$(BUILD_DIR)/generated/.stamp: $(BUILD_DIR)/pages.elf layout.json ../rsp_imem_paging/pack/main.go
	GO111MODULE=off go run ../rsp_imem_paging/pack -elf $(BUILD_DIR)/pages.elf -plan layout.json -out $(BUILD_DIR)/generated
	@touch $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/oracle.o: ../kernels/gemv_i4.c ../kernels/t64_kernels.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)
host-test:
	GO111MODULE=off go test ./gen ./runner ./analyze ../rsp_imem_paging/pack
	python3 -m unittest test_estimate.py
test: all host-test
