ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_ELFCOMPRESS = 0
T64_ROWPAIR_BUILD_ID ?= unbuilt

CFLAGS += -I. -I$(BUILD_DIR) -DT64_ROWPAIR_BUILD_ID='"$(T64_ROWPAIR_BUILD_ID)"'

include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 RDRAM Row Pair"
LDFLAGS += --wrap=debug_assert_func_f

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all generate_cases host-test
all: t64_rdram_rowpair_probe.z64

generate_cases: gen_cases.py
	@mkdir -p $(BUILD_DIR)
	python3 gen_cases.py --outdir $(BUILD_DIR)

$(BUILD_DIR)/cases_gen.h $(BUILD_DIR)/case_list.json: generate_cases

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/cases_gen.h ../crash_recovery.h ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_rdram_rowpair_probe.elf: $(OBJS)

t64_rdram_rowpair_probe.z64: $(BUILD_DIR)/t64_rdram_rowpair_probe.elf

host-test:
	python3 -m unittest -v test_verify_capture.py

.PHONY: all clean
clean:
	rm -rf build t64_rdram_rowpair_probe.z64


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<