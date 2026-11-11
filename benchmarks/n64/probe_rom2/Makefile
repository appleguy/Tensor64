ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 Probe ROM 2"
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -DT64_ROM_BUILD_ID='"t64rom2:probe_rom2_v1"'
ifneq ($(strip $(PI_EXPECTED_CRC)),)
CFLAGS += -DPI_EXPECTED_CRC=$(PI_EXPECTED_CRC)
endif

include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/hardware_telemetry.o \
	$(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean
all: t64_probe_rom2.z64

t64_probe_rom2.z64: $(BUILD_DIR)/t64_probe_rom2.elf $(BUILD_DIR)/t64_probe_rom2.dfs

$(BUILD_DIR)/t64_probe_rom2.dfs: $(BUILD_DIR)/fsroot/probe_rom2_pi.bin

$(BUILD_DIR)/fsroot/probe_rom2_pi.bin: ../gen_pi_payload.py
	@mkdir -p $(dir $@)
	python3 $< $@ --size 1114112

$(BUILD_DIR)/main.o: main.c ../crash_recovery.h ../hardware_telemetry.h ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -O2 -o $@ $<

$(BUILD_DIR)/hardware_telemetry.o: ../hardware_telemetry.c ../hardware_telemetry.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -O2 -o $@ $<

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -O2 -o $@ $<

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -O2 -o $@ $<

$(BUILD_DIR)/t64_probe_rom2.elf: $(OBJS)

clean:
	rm -rf $(BUILD_DIR) t64_probe_rom2.z64


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<