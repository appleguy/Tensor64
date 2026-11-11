ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR ?= build
N64_ROM_TITLE = "T64 EBUS A-P1"
N64_ROM_ELFCOMPRESS = 0
T64_EBUS_BUILD_ID ?= unbuilt

CFLAGS += -I. -DT64_EBUS_BUILD_ID='"$(T64_EBUS_BUILD_ID)"'

include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/ebus_win.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean
all: t64_ebus_probe.z64

cases_gen.h case_list.json: gen_cases.py
	python3 gen_cases.py

t64_ebus_probe.z64: $(BUILD_DIR)/t64_ebus_probe.elf

$(BUILD_DIR)/main.o: main.c cases_gen.h ../crash_recovery.h ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_ebus_probe.elf: $(OBJS)

clean:
	rm -rf build t64_ebus_probe.z64


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<