ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

.DEFAULT_GOAL := all
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/probe_rom1a
BUILD_DIR ?= obj
ROM_BUILD_ID ?= missing
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k

CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math \
          -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0

include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
N64_ROM_TITLE = "T64 Probe ROM 1a"

OBJS = $(BUILD_DIR)/main.o \
       $(BUILD_DIR)/hardware_telemetry.o \
       $(BUILD_DIR)/sc64aux.o \
       $(BUILD_DIR)/crash_recovery.o \
       $(BUILD_DIR)/rsp_scaled_i4.o \
       $(BUILD_DIR)/rsp_i4_probe.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean
all: probe_rom1a.z64
	# SRAM capture tooling expects the established NZL ROM header marker.
	printf 'NZL' | dd of=probe_rom1a.z64 bs=1 seek=59 conv=notrunc 2>/dev/null

probe_rom1a.z64: $(BUILD_DIR)/probe_rom1a.elf
$(BUILD_DIR)/probe_rom1a.elf: $(OBJS)

$(BUILD_DIR)/main.o: $(SOURCE_DIR)/main.c $(SOURCE_DIR)/oracle_contract.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/rsp_scaled_i4.o: $(PROJECT_ROOT)/benchmarks/n64/kernels/rsp_scaled_i4.S
	@mkdir -p $(dir $@)
	set -e; \
	FILENAME="$(notdir $(basename $@))"; \
	SYMPREFIX="$(subst .,_,$(subst /,_,$(basename $@)))"; \
	TEXTSECTION="$(basename $@).text"; \
	DATASECTION="$(basename $@).data"; \
	BINARY="$(basename $@).elf"; \
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -Wl,-Map=$(BUILD_DIR)/$(notdir $(basename $@)).map -o $@ $<; \
	mv "$@" $$BINARY; \
	$(N64_OBJCOPY) -O binary -j .text $$BINARY $$TEXTSECTION.bin; \
	$(N64_OBJCOPY) -O binary -j .data $$BINARY $$DATASECTION.bin; \
	$(N64_OBJCOPY) -I binary -O elf32-bigmips -B mips4300 \
		--redefine-sym _binary_$${SYMPREFIX}_text_bin_start=$${FILENAME}_text_start \
		--redefine-sym _binary_$${SYMPREFIX}_text_bin_end=$${FILENAME}_text_end \
		--redefine-sym _binary_$${SYMPREFIX}_text_bin_size=$${FILENAME}_text_size \
		--set-section-alignment .data=8 --rename-section .text=.data $$TEXTSECTION.bin $$TEXTSECTION.o; \
	$(N64_OBJCOPY) -I binary -O elf32-bigmips -B mips4300 \
		--redefine-sym _binary_$${SYMPREFIX}_data_bin_start=$${FILENAME}_data_start \
		--redefine-sym _binary_$${SYMPREFIX}_data_bin_end=$${FILENAME}_data_end \
		--redefine-sym _binary_$${SYMPREFIX}_data_bin_size=$${FILENAME}_data_size \
		--set-section-alignment .data=8 --rename-section .text=.data $$DATASECTION.bin $$DATASECTION.o; \
	$(N64_SIZE) -G $$BINARY; \
	$(N64_LD) -relocatable $$TEXTSECTION.o $$DATASECTION.o -o $@; \
	rm $$TEXTSECTION.bin $$DATASECTION.bin $$TEXTSECTION.o $$DATASECTION.o

clean:
	rm -f probe_rom1a.z64 $(BUILD_DIR)/probe_rom1a.elf $(OBJS) $(BUILD_DIR)/*.d

-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<