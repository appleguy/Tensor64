N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj
N64_ROM_TITLE = "T64 Q8 SD Overlap"
N64_ROM_SAVETYPE =
include $(N64_INST)/include/n64.mk

T64_BUILD_SHA ?= $(shell git -C $(SOURCE_DIR) rev-parse --short=8 HEAD)
CFLAGS += -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\"
HOST_CC ?= cc
HOST_CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
PAYLOAD = $(SOURCE_DIR)/../q8_pi_capture/payload.py

.PHONY: all test cadence consumer volume join engine stream extent pace window rsp rsp-look rsp-live rsp-resident rsp-cache duo sd-slice sd-gated sd-gated-watch sd-gated-place sd-gated-order sd-gated-cross sd-gated-factor sd-gated-look sd-gated-look-watch sd-tail-release sd-bridge sd-mid sd-chain sd-chain-watch sd-chain-slots sd-chain-length sd-chain-tile sd-chain-tile-watch sd-chain-probe sd-chain-hot sd-chain-partition sd-chain-phase sd-chain-distinct sd-chain-balance sd-chain-resident sd-chain-resident-watch sd-chain-all-hot sd-restart sd-phase sd-phase-cross sd-phase-split sd-phase-holdout watch scan retire
all: q8_sd_overlap.z64
RSP_GUESTS := q8_sd_rsp q8_sd_rsp_look q8_sd_watch q8_sd_rsp_live q8_sd_scan q8_sd_rsp_resident q8_sd_retire q8_sd_rsp_cache q8_sd_duo q8_sd_slice q8_sd_gated q8_sd_gated_watch q8_sd_gated_place q8_sd_gated_order q8_sd_gated_cross q8_sd_gated_factor q8_sd_gated_look q8_sd_gated_look_watch q8_sd_tail_release q8_sd_bridge q8_sd_mid q8_sd_chain q8_sd_chain_watch q8_sd_chain_slots q8_sd_chain_length q8_sd_chain_tile q8_sd_chain_tile_watch q8_sd_chain_probe q8_sd_chain_hot q8_sd_chain_partition q8_sd_chain_phase q8_sd_chain_distinct q8_sd_chain_balance q8_sd_chain_resident q8_sd_chain_resident_watch q8_sd_chain_all_hot
GUESTS := q8_sd_overlap q8_sd_cadence q8_sd_consumer q8_sd_volume q8_sd_join q8_sd_engine q8_sd_stream q8_sd_extent q8_sd_pace q8_sd_window q8_sd_restart q8_sd_phase q8_sd_phase_cross q8_sd_phase_split q8_sd_phase_holdout $(RSP_GUESTS)
GUEST_ELFS := $(addprefix $(BUILD_DIR)/,$(addsuffix .elf,$(GUESTS)))

# The packer excludes the 4 KiB boot header from --offset.
$(addsuffix .z64,$(GUESTS)): %.z64: $(BUILD_DIR)/%.elf $(BUILD_DIR)/payload.bin $(SOURCE_DIR)/Makefile
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c 0 $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --offset 389120 $(BUILD_DIR)/payload.bin

q8_sd_consumer.z64: N64_ROM_TITLE = "T64 Q8 SD Consumer"
q8_sd_volume.z64: N64_ROM_TITLE = "T64 Q8 SD Volume"
q8_sd_join.z64: N64_ROM_TITLE = "T64 Q8 SD Join"
q8_sd_engine.z64: N64_ROM_TITLE = "T64 Q8 SD Engine"
q8_sd_stream.z64: N64_ROM_TITLE = "T64 Q8 SD Stream"
q8_sd_extent.z64: N64_ROM_TITLE = "T64 Q8 SD Extent"
q8_sd_window.z64: N64_ROM_TITLE = "T64 Q8 SD Window"
q8_sd_restart.z64: N64_ROM_TITLE = "T64 Q8 SD Restart"
q8_sd_phase.z64: N64_ROM_TITLE = "T64 Q8 SD Phase"
q8_sd_phase_cross.z64: N64_ROM_TITLE = "T64 Q8 SD Cross"
q8_sd_phase_holdout.z64: N64_ROM_TITLE = "T64 Q8 Phase Hold"
q8_sd_phase_split.z64: N64_ROM_TITLE = "T64 Q8 SD Split"
q8_sd_rsp.z64: N64_ROM_TITLE = "T64 Q8 SD RSP"
q8_sd_rsp_look.z64: N64_ROM_TITLE = "T64 Q8 SD RSP Look"
q8_sd_rsp_live.z64: N64_ROM_TITLE = "T64 Q8 SD RSP Live"
q8_sd_rsp_resident.z64: N64_ROM_TITLE = "T64 Q8 SD Resident"
q8_sd_rsp_cache.z64: N64_ROM_TITLE = "T64 Q8 SD Cache"
Q8_CACHE_CLEAR_INDEX ?= 0x1000
# Move the alias one cache period closer so the ROM keeps its fixed payload offset.
q8_sd_duo.z64: N64_ROM_TITLE = "T64 Q8 SD Duo"
q8_sd_slice.z64: N64_ROM_TITLE = "T64 Q8 SD Slice"
q8_sd_gated.z64: N64_ROM_TITLE = "T64 Q8 SD Gated"
q8_sd_gated_watch.z64: N64_ROM_TITLE = "T64 Q8 Gated Watch"
q8_sd_gated_place.z64: N64_ROM_TITLE = "T64 Q8 Gated Place"
q8_sd_gated_order.z64: N64_ROM_TITLE = "T64 Q8 Gated Order"
q8_sd_gated_cross.z64: N64_ROM_TITLE = "T64 Q8 Gated Cross"
q8_sd_gated_factor.z64: N64_ROM_TITLE = "T64 Q8 Gated Factor"
q8_sd_gated_look.z64: N64_ROM_TITLE = "T64 Q8 Gated Look"
q8_sd_gated_look_watch.z64: N64_ROM_TITLE = "T64 Q8 Gated Look SD"
q8_sd_tail_release.z64: N64_ROM_TITLE = "T64 Q8 Tail Release"
q8_sd_bridge.z64: N64_ROM_TITLE = "T64 Q8 SD Bridge"
q8_sd_mid.z64: N64_ROM_TITLE = "T64 Q8 SD Mid"
q8_sd_chain.z64: N64_ROM_TITLE = "T64 Q8 SD Chain"
q8_sd_chain_watch.z64: N64_ROM_TITLE = "T64 Q8 Chain Watch"
q8_sd_chain_slots.z64: N64_ROM_TITLE = "T64 Q8 Chain Slots"
q8_sd_chain_length.z64: N64_ROM_TITLE = "T64 Q8 Chain Length"
q8_sd_chain_tile.z64: N64_ROM_TITLE = "T64 Q8 Chain Tile"
q8_sd_chain_tile_watch.z64: N64_ROM_TITLE = "T64 Q8 Tile Watch"
q8_sd_chain_probe.z64: N64_ROM_TITLE = "T64 Q8 Chain Probe"
q8_sd_chain_hot.z64: N64_ROM_TITLE = "T64 Q8 Chain Hot"
q8_sd_chain_partition.z64: N64_ROM_TITLE = "T64 Q8 SD Partitions"
q8_sd_chain_phase.z64: N64_ROM_TITLE = "T64 Q8 SD ChainPhase"
q8_sd_chain_distinct.z64: N64_ROM_TITLE = "T64 Q8 SD Distinct"
q8_sd_chain_balance.z64: N64_ROM_TITLE = "T64 Q8 SD Balance"
q8_sd_chain_resident.z64: N64_ROM_TITLE = "T64 Q8 Chain Resident"
q8_sd_chain_resident_watch.z64: N64_ROM_TITLE = "T64 Q8 Res Watch"
q8_sd_chain_all_hot.z64: N64_ROM_TITLE = "T64 Q8 All Hot"
Q8_COMPACT_CACHE_ROMS := q8_sd_gated_watch q8_sd_gated_place q8_sd_gated_order q8_sd_gated_cross q8_sd_gated_factor q8_sd_gated_look q8_sd_gated_look_watch q8_sd_tail_release q8_sd_bridge q8_sd_mid q8_sd_chain q8_sd_chain_watch q8_sd_chain_slots q8_sd_chain_length q8_sd_chain_tile q8_sd_chain_tile_watch q8_sd_chain_probe q8_sd_chain_hot q8_sd_chain_partition q8_sd_chain_phase q8_sd_chain_distinct q8_sd_chain_balance q8_sd_chain_resident q8_sd_chain_resident_watch q8_sd_chain_all_hot
Q8_CACHE_ROMS := q8_sd_rsp_cache q8_sd_duo q8_sd_slice q8_sd_gated $(Q8_COMPACT_CACHE_ROMS)
$(addsuffix .z64,$(filter-out $(Q8_COMPACT_CACHE_ROMS),$(Q8_CACHE_ROMS))): N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x14000 --defsym=q8_clear_index=$(Q8_CACHE_CLEAR_INDEX) $(N64_LDFLAGS)
# The observer moves SDK helpers and adds ROM text. Shift the clear color
# and save one whole cache period in alias padding before the fixed payload.
$(addsuffix .z64,$(filter-out q8_sd_gated_look_watch q8_sd_tail_release q8_sd_bridge q8_sd_mid q8_sd_chain q8_sd_chain_watch q8_sd_chain_slots q8_sd_chain_length q8_sd_chain_tile q8_sd_chain_tile_watch q8_sd_chain_probe q8_sd_chain_hot q8_sd_chain_partition q8_sd_chain_phase q8_sd_chain_distinct q8_sd_chain_balance q8_sd_chain_resident q8_sd_chain_resident_watch q8_sd_chain_all_hot,$(Q8_COMPACT_CACHE_ROMS))): N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x1800 $(N64_LDFLAGS)
# The combined observer link puts rsp_read_data in the old clear sets.
q8_sd_gated_look_watch.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2800 $(N64_LDFLAGS)
q8_sd_tail_release.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2a00 $(N64_LDFLAGS)
q8_sd_bridge.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2a00 $(N64_LDFLAGS)
q8_sd_mid.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2200 $(N64_LDFLAGS)
q8_sd_chain.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2a00 $(N64_LDFLAGS)
q8_sd_chain_watch.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2200 $(N64_LDFLAGS)
# The fixed-length slots link places rsp_read_data at the old clear color.
q8_sd_chain_slots.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x1900 $(N64_LDFLAGS)
q8_sd_chain_length.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2200 $(N64_LDFLAGS)
q8_sd_chain_tile.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2200 $(N64_LDFLAGS)
# The recorder link moves the SP load/read helpers into the unrecorded tile color.
q8_sd_chain_tile_watch.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2a00 $(N64_LDFLAGS)
# The partition guest shifts the SDK RSP launch helper into the recorder guest's clear sets.
q8_sd_chain_partition.z64 q8_sd_chain_phase.z64 q8_sd_chain_distinct.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2e00 $(N64_LDFLAGS)
q8_sd_chain_balance.z64 q8_sd_chain_resident.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x1800 $(N64_LDFLAGS)
# Keep the fixed payload offset with the larger recorder link and symbol table.
q8_sd_chain_resident_watch.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0xc000 --defsym=q8_clear_index=0x1000 $(N64_LDFLAGS)
q8_sd_chain_all_hot.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2800 $(N64_LDFLAGS)
q8_sd_chain_probe.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2a00 $(N64_LDFLAGS)
q8_sd_chain_hot.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_sd_rsp_cache.ld --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x2a00 $(N64_LDFLAGS)
q8_sd_watch.z64: N64_ROM_TITLE = "T64 Q8 SD Watch"
q8_sd_scan.z64: N64_ROM_TITLE = "T64 Q8 SD HEAD Scan"
q8_sd_retire.z64: N64_ROM_TITLE = "T64 Q8 HEAD Window"
q8_sd_retire.z64: $(SOURCE_DIR)/Makefile
q8_sd_pace.z64: N64_ROM_TITLE = "T64 Q8 SD Pace"
$(GUEST_ELFS): $(BUILD_DIR)/%.elf: $(BUILD_DIR)/%.o $(BUILD_DIR)/crash_recovery.o \
                        $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/t64_status_romfs.o
$(GUEST_ELFS): LDFLAGS += --wrap=debug_assert_func_f

$(BUILD_DIR)/q8_sd_cadence.o: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_CADENCE -c $< -o $@

$(BUILD_DIR)/q8_sd_consumer.o: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_CADENCE -DSDOV_CONSUMER -c $< -o $@

$(BUILD_DIR)/q8_sd_volume.o: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_CADENCE -DSDOV_CONSUMER -DSDOV_VOLUME -c $< -o $@

$(BUILD_DIR)/q8_sd_join.o: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_CADENCE -DSDOV_CONSUMER -DSDOV_JOIN -c $< -o $@

$(BUILD_DIR)/q8_sd_engine.o: $(SOURCE_DIR)/q8_sd_overlap.c $(SOURCE_DIR)/q8_sd_engine.inc
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_ENGINE -c $< -o $@

$(BUILD_DIR)/q8_sd_stream.o: $(SOURCE_DIR)/q8_sd_overlap.c $(SOURCE_DIR)/q8_sd_engine.inc $(SOURCE_DIR)/q8_sd_stream.inc
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_ENGINE -DSDOV_STREAM -c $< -o $@

$(BUILD_DIR)/q8_sd_pace.o: $(SOURCE_DIR)/q8_sd_overlap.c $(SOURCE_DIR)/q8_sd_engine.inc $(SOURCE_DIR)/q8_sd_stream.inc
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_ENGINE -DSDOV_STREAM -DSDOV_PACE -c $< -o $@

$(BUILD_DIR)/q8_sd_extent.o: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_EXTENT -c $< -o $@

$(BUILD_DIR)/q8_sd_window.o: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_EXTENT -DSDOV_WINDOW -c $< -o $@

$(BUILD_DIR)/q8_sd_phase.o: PHASE_DEFINE := -DSDOV_PHASE
$(BUILD_DIR)/q8_sd_phase_cross.o: PHASE_DEFINE := -DSDOV_PHASE -DSDOV_PHASE_CROSS
$(BUILD_DIR)/q8_sd_phase_holdout.o: PHASE_DEFINE := -DSDOV_PHASE -DSDOV_PHASE_HOLDOUT
$(BUILD_DIR)/q8_sd_phase_split.o: PHASE_DEFINE := -DSDOV_PHASE -DSDOV_PHASE_SPLIT
$(BUILD_DIR)/q8_sd_restart.o $(BUILD_DIR)/q8_sd_phase.o $(BUILD_DIR)/q8_sd_phase_cross.o $(BUILD_DIR)/q8_sd_phase_split.o $(BUILD_DIR)/q8_sd_phase_holdout.o: $(SOURCE_DIR)/q8_sd_overlap.c $(SOURCE_DIR)/q8_sd_engine.inc $(SOURCE_DIR)/q8_sd_restart.inc
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DSDOV_ENGINE -DSDOV_EXTENT -DSDOV_WINDOW -DSDOV_RESTART $(PHASE_DEFINE) -c $< -o $@

RSP_OBJECTS := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(RSP_GUESTS)))
$(addprefix $(BUILD_DIR)/,$(addsuffix .elf,$(RSP_GUESTS))): $(BUILD_DIR)/rsp_wfmt_q8_pre.o
$(BUILD_DIR)/q8_sd_rsp_resident.elf $(BUILD_DIR)/q8_sd_chain_resident.elf $(BUILD_DIR)/q8_sd_chain_resident_watch.elf $(BUILD_DIR)/q8_sd_chain_all_hot.elf: $(BUILD_DIR)/rsp_q8_resident.o
Q8_CACHE_OBJECTS := $(addprefix $(BUILD_DIR)/,$(Q8_CACHE_ROMS))
$(addsuffix .elf,$(Q8_CACHE_OBJECTS)): $(SOURCE_DIR)/q8_sd_rsp_cache.ld
$(addsuffix .o,$(Q8_CACHE_OBJECTS)): RSP_CODEGEN := -fno-ipa-icf
$(BUILD_DIR)/q8_sd_rsp_look.o: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD
$(BUILD_DIR)/q8_sd_rsp_live.o $(BUILD_DIR)/q8_sd_rsp_live_host: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD -DSDOV_RSP_LIVE
$(BUILD_DIR)/q8_sd_rsp_resident.o $(BUILD_DIR)/q8_sd_rsp_resident_host: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD -DSDOV_RSP_RESIDENT
$(BUILD_DIR)/q8_sd_rsp_cache.o $(BUILD_DIR)/q8_sd_rsp_cache_host: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD -DSDOV_RSP_CACHE
Q8_DUO_DEFINES := -DSDOV_RSP_LOOKAHEAD -DSDOV_RSP_CACHE -DSDOV_DUO
Q8_GATED_DEFINES := $(Q8_DUO_DEFINES) -DSDOV_SLICE -DSDOV_GATED
$(BUILD_DIR)/q8_sd_duo.o $(BUILD_DIR)/q8_sd_duo_host: RSP_LOOK_DEFINE := $(Q8_DUO_DEFINES)
$(BUILD_DIR)/q8_sd_slice.o $(BUILD_DIR)/q8_sd_slice_host: RSP_LOOK_DEFINE := $(Q8_DUO_DEFINES) -DSDOV_SLICE
$(BUILD_DIR)/q8_sd_gated.o $(BUILD_DIR)/q8_sd_gated_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES)
$(BUILD_DIR)/q8_sd_gated_watch.o $(BUILD_DIR)/q8_sd_gated_watch_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_WATCH
$(BUILD_DIR)/q8_sd_gated_place.o $(BUILD_DIR)/q8_sd_gated_place_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_PLACE
$(BUILD_DIR)/q8_sd_gated_order.o $(BUILD_DIR)/q8_sd_gated_order_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_ORDER
$(BUILD_DIR)/q8_sd_gated_cross.o $(BUILD_DIR)/q8_sd_gated_cross_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_PLACE -DSDOV_CROSS
$(BUILD_DIR)/q8_sd_gated_factor.o $(BUILD_DIR)/q8_sd_gated_factor_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_PLACE -DSDOV_CROSS -DSDOV_FACTOR
$(BUILD_DIR)/q8_sd_gated_look.o $(BUILD_DIR)/q8_sd_gated_look_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK
$(BUILD_DIR)/q8_sd_gated_look_watch.o $(BUILD_DIR)/q8_sd_gated_look_watch_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_WATCH
$(BUILD_DIR)/q8_sd_tail_release.o $(BUILD_DIR)/q8_sd_tail_release_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_WATCH -DSDOV_TAIL_RELEASE
$(BUILD_DIR)/q8_sd_bridge.o $(BUILD_DIR)/q8_sd_bridge_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_WATCH -DSDOV_BRIDGE
$(BUILD_DIR)/q8_sd_mid.o $(BUILD_DIR)/q8_sd_mid_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_WATCH -DSDOV_BRIDGE -DSDOV_MID
$(BUILD_DIR)/q8_sd_chain.o $(BUILD_DIR)/q8_sd_chain_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN
$(BUILD_DIR)/q8_sd_chain_watch.o $(BUILD_DIR)/q8_sd_chain_watch_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_WATCH -DSDOV_CHAIN_WATCH
$(BUILD_DIR)/q8_sd_chain_slots.o $(BUILD_DIR)/q8_sd_chain_slots_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS
$(BUILD_DIR)/q8_sd_chain_length.o $(BUILD_DIR)/q8_sd_chain_length_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_LENGTH
$(BUILD_DIR)/q8_sd_chain_tile.o $(BUILD_DIR)/q8_sd_chain_tile_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE
$(BUILD_DIR)/q8_sd_chain_tile_watch.o $(BUILD_DIR)/q8_sd_chain_tile_watch_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_WATCH -DSDOV_CHAIN_WATCH
$(BUILD_DIR)/q8_sd_chain_partition.o $(BUILD_DIR)/q8_sd_chain_partition_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_WATCH -DSDOV_CHAIN_WATCH -DSDOV_CHAIN_PARTITION
$(BUILD_DIR)/q8_sd_chain_phase.o $(BUILD_DIR)/q8_sd_chain_phase_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_WATCH -DSDOV_CHAIN_WATCH -DSDOV_CHAIN_PARTITION -DSDOV_CHAIN_PHASE
$(BUILD_DIR)/q8_sd_chain_distinct.o $(BUILD_DIR)/q8_sd_chain_distinct_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_WATCH -DSDOV_CHAIN_WATCH -DSDOV_CHAIN_PARTITION -DSDOV_CHAIN_PHASE -DSDOV_CHAIN_DISTINCT
$(BUILD_DIR)/q8_sd_chain_balance.o $(BUILD_DIR)/q8_sd_chain_balance_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_CHAIN_PARTITION -DSDOV_CHAIN_BALANCE
$(BUILD_DIR)/q8_sd_chain_partition.o $(BUILD_DIR)/q8_sd_chain_phase.o $(BUILD_DIR)/q8_sd_chain_distinct.o: $(SOURCE_DIR)/q8_sd_chain.inc $(SOURCE_DIR)/q8_sd_engine.inc $(SOURCE_DIR)/Makefile
$(BUILD_DIR)/q8_sd_chain_resident.o $(BUILD_DIR)/q8_sd_chain_resident_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_CHAIN_PARTITION -DSDOV_CHAIN_RESIDENT
$(BUILD_DIR)/q8_sd_chain_resident_watch.o $(BUILD_DIR)/q8_sd_chain_resident_watch_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_CHAIN_PARTITION -DSDOV_CHAIN_RESIDENT -DSDOV_WATCH -DSDOV_CHAIN_WATCH
$(BUILD_DIR)/q8_sd_chain_resident_watch.o: $(SOURCE_DIR)/q8_sd_chain.inc $(SOURCE_DIR)/q8_sd_engine.inc $(SOURCE_DIR)/Makefile
$(BUILD_DIR)/q8_sd_chain_all_hot.o $(BUILD_DIR)/q8_sd_chain_all_hot_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_CHAIN_RESIDENT -DSDOV_CHAIN_ALL_HOT
$(BUILD_DIR)/q8_sd_chain_all_hot.o: $(SOURCE_DIR)/q8_sd_chain_all_hot.inc
$(BUILD_DIR)/q8_sd_chain_balance.o $(BUILD_DIR)/q8_sd_chain_resident.o $(BUILD_DIR)/q8_sd_chain_all_hot.o: $(SOURCE_DIR)/q8_sd_chain.inc $(SOURCE_DIR)/Makefile
$(BUILD_DIR)/q8_sd_chain_probe.o $(BUILD_DIR)/q8_sd_chain_probe_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_CHAIN_PROBE
$(BUILD_DIR)/q8_sd_chain_hot.o $(BUILD_DIR)/q8_sd_chain_hot_host: RSP_LOOK_DEFINE := $(Q8_GATED_DEFINES) -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE -DSDOV_CHAIN_HOT
$(BUILD_DIR)/q8_sd_chain_hot.o: $(SOURCE_DIR)/q8_sd_chain.inc $(SOURCE_DIR)/Makefile
$(BUILD_DIR)/q8_sd_chain_probe.o $(BUILD_DIR)/q8_sd_chain.o $(BUILD_DIR)/q8_sd_chain_watch.o $(BUILD_DIR)/q8_sd_chain_slots.o $(BUILD_DIR)/q8_sd_chain_length.o $(BUILD_DIR)/q8_sd_chain_tile.o $(BUILD_DIR)/q8_sd_chain_tile_watch.o: $(SOURCE_DIR)/q8_sd_chain.inc
$(BUILD_DIR)/q8_sd_chain_watch.o $(BUILD_DIR)/q8_sd_chain_tile_watch.o: $(SOURCE_DIR)/q8_sd_engine.inc
$(BUILD_DIR)/q8_sd_watch.o $(BUILD_DIR)/q8_sd_watch_host: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD -DSDOV_WATCH
$(BUILD_DIR)/q8_sd_scan.o $(BUILD_DIR)/q8_sd_scan_host: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD -DSDOV_WATCH -DSDOV_SCAN
$(BUILD_DIR)/q8_sd_retire.o $(BUILD_DIR)/q8_sd_retire_host: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD -DSDOV_WATCH -DSDOV_SCAN -DSDOV_RETIRE
$(RSP_OBJECTS): $(SOURCE_DIR)/q8_sd_overlap.c $(SOURCE_DIR)/q8_sd_rsp.inc
	@mkdir -p $(@D)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off \
		-DSDOV_EXTENT -DSDOV_WINDOW -DSDOV_RSP $(RSP_LOOK_DEFINE) $(RSP_CODEGEN) -c $< -o $@
$(BUILD_DIR)/q8_sd_watch.o $(BUILD_DIR)/q8_sd_scan.o $(BUILD_DIR)/q8_sd_retire.o $(BUILD_DIR)/q8_sd_gated_watch.o $(BUILD_DIR)/q8_sd_gated_look_watch.o $(BUILD_DIR)/q8_sd_tail_release.o $(BUILD_DIR)/q8_sd_bridge.o $(BUILD_DIR)/q8_sd_mid.o: $(SOURCE_DIR)/q8_sd_engine.inc
$(BUILD_DIR)/q8_sd_rsp_live.o $(BUILD_DIR)/q8_sd_rsp_live_host: $(SOURCE_DIR)/q8_sd_rsp_live.inc
$(BUILD_DIR)/q8_sd_rsp_resident.o $(BUILD_DIR)/q8_sd_rsp_resident_host: $(SOURCE_DIR)/q8_sd_rsp_resident.inc
$(addsuffix .o,$(Q8_CACHE_OBJECTS)) $(addsuffix _host,$(Q8_CACHE_OBJECTS)): $(SOURCE_DIR)/q8_sd_rsp_cache.inc $(SOURCE_DIR)/q8_sd_rsp_live.inc
$(BUILD_DIR)/q8_sd_gated_place.o $(BUILD_DIR)/q8_sd_gated_cross.o $(BUILD_DIR)/q8_sd_gated_factor.o: $(SOURCE_DIR)/q8_sd_place.inc
Q8_GATED_OBJECTS := $(addprefix $(BUILD_DIR)/,q8_sd_gated q8_sd_gated_watch q8_sd_gated_place q8_sd_gated_order q8_sd_gated_cross q8_sd_gated_factor q8_sd_gated_look q8_sd_gated_look_watch q8_sd_tail_release q8_sd_bridge q8_sd_mid q8_sd_chain q8_sd_chain_watch q8_sd_chain_slots q8_sd_chain_length q8_sd_chain_tile q8_sd_chain_tile_watch q8_sd_chain_probe q8_sd_chain_hot q8_sd_chain_partition q8_sd_chain_phase q8_sd_chain_distinct q8_sd_chain_balance q8_sd_chain_resident q8_sd_chain_resident_watch q8_sd_chain_all_hot)
$(addsuffix .o,$(Q8_GATED_OBJECTS)) $(BUILD_DIR)/q8_sd_duo.o $(BUILD_DIR)/q8_sd_slice.o: $(SOURCE_DIR)/q8_sd_duo.inc
$(addsuffix .o,$(Q8_GATED_OBJECTS)) $(addsuffix _host,$(Q8_GATED_OBJECTS)): $(SOURCE_DIR)/q8_sd_gated.inc $(SOURCE_DIR)/../tinybrain/q8_head_dot.h
$(addsuffix _host,$(Q8_GATED_OBJECTS)): HOST_LDLIBS += -lm

$(BUILD_DIR)/q8_sd_overlap.o: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(SOURCE_DIR)/../crash_recovery.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(SOURCE_DIR)/../sc64aux.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status_romfs.o: $(SOURCE_DIR)/../common/t64_status.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -c $< -o $@

$(BUILD_DIR)/payload.bin: $(PAYLOAD)
	@mkdir -p $(@D)
	python3 $< generate $@

test: $(BUILD_DIR)/q8_sd_overlap_host q8_sd_overlap.z64
	$(BUILD_DIR)/q8_sd_overlap_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_overlap.z64

cadence consumer volume join engine stream extent pace window: %: $(BUILD_DIR)/q8_sd_overlap_host q8_sd_%.z64
	$(BUILD_DIR)/q8_sd_overlap_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_$@.z64

sd-restart sd-phase: sd-%: $(BUILD_DIR)/q8_sd_%_host q8_sd_%.z64
	$< $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_$*.z64

sd-phase-cross sd-phase-split sd-phase-holdout: sd-phase-%: $(BUILD_DIR)/q8_sd_phase_%_host q8_sd_phase_%.z64
	$< $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_phase_$*.z64

$(BUILD_DIR)/q8_sd_phase_host: PHASE_DEFINE := -DSDOV_PHASE
$(BUILD_DIR)/q8_sd_phase_cross_host: PHASE_DEFINE := -DSDOV_PHASE -DSDOV_PHASE_CROSS
$(BUILD_DIR)/q8_sd_phase_holdout_host: PHASE_DEFINE := -DSDOV_PHASE -DSDOV_PHASE_HOLDOUT
$(BUILD_DIR)/q8_sd_phase_split_host: PHASE_DEFINE := -DSDOV_PHASE -DSDOV_PHASE_SPLIT
$(BUILD_DIR)/q8_sd_restart_host $(BUILD_DIR)/q8_sd_phase_host $(BUILD_DIR)/q8_sd_phase_cross_host $(BUILD_DIR)/q8_sd_phase_split_host $(BUILD_DIR)/q8_sd_phase_holdout_host: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(HOST_CC) $(HOST_CFLAGS) -DSDOV_RESTART $(PHASE_DEFINE) $< -o $@

rsp: $(BUILD_DIR)/q8_sd_rsp_host q8_sd_rsp.z64
	$(BUILD_DIR)/q8_sd_rsp_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_rsp.z64

rsp-look: $(BUILD_DIR)/q8_sd_rsp_look_host q8_sd_rsp_look.z64
	$(BUILD_DIR)/q8_sd_rsp_look_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_rsp_look.z64

rsp-live: $(BUILD_DIR)/q8_sd_rsp_live_host q8_sd_rsp_live.z64
	$(BUILD_DIR)/q8_sd_rsp_live_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_rsp_live.z64

rsp-resident: $(BUILD_DIR)/q8_sd_rsp_resident_host q8_sd_rsp_resident.z64
	$(BUILD_DIR)/q8_sd_rsp_resident_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_rsp_resident.z64

rsp-cache: Q8_CACHE_GUEST = q8_sd_rsp_cache
duo: Q8_CACHE_GUEST = q8_sd_duo
sd-slice: Q8_CACHE_GUEST = q8_sd_slice
sd-gated: Q8_CACHE_GUEST = q8_sd_gated
sd-gated-watch: Q8_CACHE_GUEST = q8_sd_gated_watch
sd-gated-place: Q8_CACHE_GUEST = q8_sd_gated_place
sd-gated-order: Q8_CACHE_GUEST = q8_sd_gated_order
sd-gated-cross: Q8_CACHE_GUEST = q8_sd_gated_cross
sd-gated-factor: Q8_CACHE_GUEST = q8_sd_gated_factor
sd-gated-look: Q8_CACHE_GUEST = q8_sd_gated_look
sd-gated-look-watch: Q8_CACHE_GUEST = q8_sd_gated_look_watch
sd-tail-release: Q8_CACHE_GUEST = q8_sd_tail_release
sd-bridge: Q8_CACHE_GUEST = q8_sd_bridge
sd-mid: Q8_CACHE_GUEST = q8_sd_mid
sd-chain: Q8_CACHE_GUEST = q8_sd_chain
sd-chain-watch: Q8_CACHE_GUEST = q8_sd_chain_watch
sd-chain-slots: Q8_CACHE_GUEST = q8_sd_chain_slots
sd-chain-length: Q8_CACHE_GUEST = q8_sd_chain_length
sd-chain-tile: Q8_CACHE_GUEST = q8_sd_chain_tile
sd-chain-tile-watch: Q8_CACHE_GUEST = q8_sd_chain_tile_watch
sd-chain-probe: Q8_CACHE_GUEST = q8_sd_chain_probe
sd-chain-hot: Q8_CACHE_GUEST = q8_sd_chain_hot
sd-chain-partition: Q8_CACHE_GUEST = q8_sd_chain_partition
sd-chain-phase: Q8_CACHE_GUEST = q8_sd_chain_phase
sd-chain-distinct: Q8_CACHE_GUEST = q8_sd_chain_distinct
sd-chain-balance: Q8_CACHE_GUEST = q8_sd_chain_balance
sd-chain-resident: Q8_CACHE_GUEST = q8_sd_chain_resident
sd-chain-resident-watch: Q8_CACHE_GUEST = q8_sd_chain_resident_watch
sd-chain-all-hot: Q8_CACHE_GUEST = q8_sd_chain_all_hot
rsp-cache: $(BUILD_DIR)/q8_sd_rsp_cache_host q8_sd_rsp_cache.z64
duo: $(BUILD_DIR)/q8_sd_duo_host q8_sd_duo.z64
sd-slice: $(BUILD_DIR)/q8_sd_slice_host q8_sd_slice.z64
sd-gated: $(BUILD_DIR)/q8_sd_gated_host q8_sd_gated.z64
sd-gated-watch: $(BUILD_DIR)/q8_sd_gated_watch_host q8_sd_gated_watch.z64
sd-gated-place: $(BUILD_DIR)/q8_sd_gated_place_host q8_sd_gated_place.z64
sd-gated-order: $(BUILD_DIR)/q8_sd_gated_order_host q8_sd_gated_order.z64
sd-gated-cross: $(BUILD_DIR)/q8_sd_gated_cross_host q8_sd_gated_cross.z64
sd-gated-factor: $(BUILD_DIR)/q8_sd_gated_factor_host q8_sd_gated_factor.z64
sd-gated-look: $(BUILD_DIR)/q8_sd_gated_look_host q8_sd_gated_look.z64
sd-gated-look-watch: $(BUILD_DIR)/q8_sd_gated_look_watch_host q8_sd_gated_look_watch.z64
sd-tail-release: $(BUILD_DIR)/q8_sd_tail_release_host q8_sd_tail_release.z64
sd-bridge: $(BUILD_DIR)/q8_sd_bridge_host q8_sd_bridge.z64
sd-mid: $(BUILD_DIR)/q8_sd_mid_host q8_sd_mid.z64
sd-chain: $(BUILD_DIR)/q8_sd_chain_host q8_sd_chain.z64
sd-chain-watch: $(BUILD_DIR)/q8_sd_chain_watch_host q8_sd_chain_watch.z64
sd-chain-slots: $(BUILD_DIR)/q8_sd_chain_slots_host q8_sd_chain_slots.z64
sd-chain-length: $(BUILD_DIR)/q8_sd_chain_length_host q8_sd_chain_length.z64
sd-chain-tile: $(BUILD_DIR)/q8_sd_chain_tile_host q8_sd_chain_tile.z64
sd-chain-tile-watch: $(BUILD_DIR)/q8_sd_chain_tile_watch_host q8_sd_chain_tile_watch.z64
sd-chain-probe: $(BUILD_DIR)/q8_sd_chain_probe_host q8_sd_chain_probe.z64
sd-chain-hot: $(BUILD_DIR)/q8_sd_chain_hot_host q8_sd_chain_hot.z64
sd-chain-partition: $(BUILD_DIR)/q8_sd_chain_partition_host q8_sd_chain_partition.z64
sd-chain-phase: $(BUILD_DIR)/q8_sd_chain_phase_host q8_sd_chain_phase.z64
sd-chain-distinct: $(BUILD_DIR)/q8_sd_chain_distinct_host q8_sd_chain_distinct.z64
sd-chain-balance: $(BUILD_DIR)/q8_sd_chain_balance_host q8_sd_chain_balance.z64
sd-chain-resident: $(BUILD_DIR)/q8_sd_chain_resident_host q8_sd_chain_resident.z64
sd-chain-resident-watch: $(BUILD_DIR)/q8_sd_chain_resident_watch_host q8_sd_chain_resident_watch.z64
sd-chain-all-hot: $(BUILD_DIR)/q8_sd_chain_all_hot_host q8_sd_chain_all_hot.z64
rsp-cache duo sd-slice sd-gated sd-gated-watch sd-gated-place sd-gated-order sd-gated-cross sd-gated-factor sd-gated-look sd-gated-look-watch sd-tail-release sd-bridge sd-mid sd-chain sd-chain-watch sd-chain-slots sd-chain-length sd-chain-tile sd-chain-tile-watch sd-chain-probe sd-chain-hot sd-chain-partition sd-chain-phase sd-chain-distinct sd-chain-balance sd-chain-resident sd-chain-resident-watch sd-chain-all-hot:
	$(BUILD_DIR)/$(Q8_CACHE_GUEST)_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify $(Q8_CACHE_GUEST).z64
	python3 $(SOURCE_DIR)/verify_q8_rsp_cache.py $(N64_OBJDUMP) $(BUILD_DIR)/$(Q8_CACHE_GUEST).elf

watch scan retire: %: $(BUILD_DIR)/q8_sd_%_host q8_sd_%.z64
	$(BUILD_DIR)/q8_sd_$@_host $(BUILD_DIR)/payload.bin
	python3 $(PAYLOAD) verify q8_sd_$@.z64

$(BUILD_DIR)/q8_sd_rsp_look_host: RSP_LOOK_DEFINE := -DSDOV_RSP_LOOKAHEAD
$(addsuffix _host,$(basename $(RSP_OBJECTS))): $(SOURCE_DIR)/q8_sd_overlap.c $(SOURCE_DIR)/q8_sd_rsp.inc
	@mkdir -p $(@D)
	$(HOST_CC) $(HOST_CFLAGS) -fno-fast-math -ffp-contract=off -DSDOV_RSP $(RSP_LOOK_DEFINE) $< -o $@ $(HOST_LDLIBS)

$(BUILD_DIR)/q8_sd_overlap_host: $(SOURCE_DIR)/q8_sd_overlap.c
	@mkdir -p $(@D)
	$(HOST_CC) $(HOST_CFLAGS) $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
