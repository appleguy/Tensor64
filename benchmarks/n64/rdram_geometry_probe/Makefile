ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 RDRAM Geometry"
N64_ROM_ELFCOMPRESS = 0
T64_RDGEO_BUILD_ID ?= unbuilt
T64_RDGEO_SUITE ?= geometry
T64_RDGEO_STATE_STABILITY ?= 0
PI_ASSET_BYTES = $(if $(filter boundary,$(T64_RDGEO_SUITE)),393216,327680)

CFLAGS += -I. -DT64_RDGEO_BUILD_ID='"$(T64_RDGEO_BUILD_ID)"'
T64_RDGEO_MAIN_OBJECT = $(BUILD_DIR)/main.o
ifeq ($(T64_RDGEO_STATE_STABILITY),1)
ifneq ($(T64_RDGEO_SUITE),boundary)
$(error T64_RDGEO_STATE_STABILITY=1 requires T64_RDGEO_SUITE=boundary)
endif
ifeq ($(strip $(T64_RDGEO_SOURCE_COMMIT)),)
$(error T64_RDGEO_SOURCE_COMMIT must identify the source revision used for a stability build)
endif
CFLAGS += -DT64_RDGEO_SOURCE_COMMIT='"$(T64_RDGEO_SOURCE_COMMIT)"'
T64_RDGEO_MAIN_OBJECT = $(BUILD_DIR)/main_stability.o
endif

include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

OBJS = $(T64_RDGEO_MAIN_OBJECT) $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean
all: t64_rdram_geometry.z64

cases_gen.h case_list.json: gen_cases.py
	python3 gen_cases.py --suite $(T64_RDGEO_SUITE)

t64_rdram_geometry.z64: $(BUILD_DIR)/t64_rdram_geometry.elf $(BUILD_DIR)/t64_rdram_geometry.dfs

$(BUILD_DIR)/t64_rdram_geometry.dfs: $(BUILD_DIR)/fsroot/geo_pi.bin

$(BUILD_DIR)/fsroot/geo_pi.bin: ../gen_pi_payload.py
	@mkdir -p $(dir $@)
	python3 $< $@ --size $(PI_ASSET_BYTES)

$(BUILD_DIR)/main.o: main.c cases_gen.h ../crash_recovery.h ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/main_stability.o: main_stability.c main.c cases_gen.h ../crash_recovery.h ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_rdram_geometry.elf: $(OBJS)

clean:
	rm -rf build t64_rdram_geometry.z64 cases_gen.h case_list.json


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<