N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
PROJECT_ROOT := ../../..
SOURCE_DIR := .
BUILD_DIR := obj
N64_MKDFS_ROOT := $(BUILD_DIR)/fsroot
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_ROM_TITLE = "T64 RSP WFmt"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
T64_BUILD_SHA ?= $(shell git rev-parse --short=8 HEAD)
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

UCODES = rsp_wfmt_w16 rsp_wfmt_w8_lpv rsp_wfmt_w8_luv rsp_wfmt_w4_serial rsp_wfmt_w4_grouped rsp_wfmt_w4_swpipe rsp_wfmt_w4_dualfill \
         rsp_wfmt_w2_xd rsp_wfmt_w4_xd rsp_wfmt_w3_vcc rsp_wfmt_t_vcc rsp_wfmt_w4_bat rsp_wfmt_t5_bat \
         rsp_wfmt_w4_cmp rsp_wfmt_w4_bfp rsp_wfmt_mpeg
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
       $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\"

HOST_CC ?= cc
.PHONY: all clean generate test
q8_block_test.z64: $(BUILD_DIR)/q8_block_test.elf
q8_block_test.z64: N64_ROM_TITLE = "T64 Signed Q8 Dot"
q8_block_test.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_block_test.elf: $(BUILD_DIR)/q8_block_test.o $(BUILD_DIR)/rsp_wfmt_q8_block.o

q8_preinterleaved_test.z64: $(BUILD_DIR)/q8_preinterleaved_test.elf
q8_preinterleaved_test.z64: N64_ROM_TITLE = "T64 Q8 Head Band"
q8_preinterleaved_test.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_preinterleaved_test.elf: $(BUILD_DIR)/q8_preinterleaved_test.o \
    $(BUILD_DIR)/rsp_wfmt_q8_block.o $(BUILD_DIR)/rsp_wfmt_q8_pre.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs.o
$(BUILD_DIR)/q8_preinterleaved_test.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_preinterleaved_test.o: $(SOURCE_DIR)/q8_block_test.c $(BUILD_DIR)/q8_band_generated.h
	$(CC) $(CFLAGS) -DQ8_PREINTERLEAVED -I$(BUILD_DIR) -c $< -o $@
# Standalone matched RSP schedules. Build the ROM entirely under BUILD_DIR.
q8-issue: $(BUILD_DIR)/q8_issue.z64
.PHONY: q8-issue q8-issue-host
$(BUILD_DIR)/q8_issue.z64: $(BUILD_DIR)/q8_issue.elf
$(BUILD_DIR)/q8_issue.z64: N64_ROM_TITLE = "T64 Q8 RSP Issue"
$(BUILD_DIR)/q8_issue.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_issue.z64:
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
$(BUILD_DIR)/q8_issue.elf: $(BUILD_DIR)/q8_issue.o $(BUILD_DIR)/rsp_wfmt_q8_pre.o \
    $(BUILD_DIR)/rsp_wfmt_q8_issue.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
    $(BUILD_DIR)/t64_status_romfs.o
$(BUILD_DIR)/q8_issue.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_issue.o: CFLAGS += -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8issue27\"
Q8_ISSUE_FLAGS := -DQ8_PREINTERLEAVED -DQ8_ISSUE -I$(BUILD_DIR)
Q8_ISSUE_SOURCE := $(SOURCE_DIR)/q8_block_test.c $(SOURCE_DIR)/q8_issue_bench.inc $(BUILD_DIR)/q8_band_generated.h
$(BUILD_DIR)/q8_issue.o: $(Q8_ISSUE_SOURCE)
	$(CC) $(CFLAGS) $(Q8_ISSUE_FLAGS) -c $< -o $@
q8-issue-host: $(BUILD_DIR)/q8_issue_host
	$(BUILD_DIR)/q8_issue_host
$(BUILD_DIR)/q8_issue_host: $(Q8_ISSUE_SOURCE)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined $(Q8_ISSUE_FLAGS) $< -o $@ -lm

# Same packet geometry and band harness with a biased FP32 treatment.
q8-packet: $(BUILD_DIR)/q8_packet.z64
.PHONY: q8-packet q8-packet-host
$(BUILD_DIR)/q8_packet.z64: $(BUILD_DIR)/q8_packet.elf
$(BUILD_DIR)/q8_packet.z64: N64_ROM_TITLE = "T64 Q8 FP32 Packet"
$(BUILD_DIR)/q8_packet.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_packet.z64:
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
$(BUILD_DIR)/q8_packet.elf: $(BUILD_DIR)/q8_packet.o $(BUILD_DIR)/rsp_wfmt_q8_issue.o \
    $(BUILD_DIR)/rsp_wfmt_q8_packet.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
    $(BUILD_DIR)/t64_status_romfs.o
$(BUILD_DIR)/q8_packet.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/rsp_wfmt_q8_packet.o: $(SOURCE_DIR)/rsp_wfmt_q8_issue.S
$(BUILD_DIR)/q8_packet.o: CFLAGS += -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8packet27\"
Q8_PACKET_FLAGS := $(Q8_ISSUE_FLAGS) -DQ8_PACKET
Q8_PACKET_SOURCE := $(Q8_ISSUE_SOURCE) $(SOURCE_DIR)/q8_packet_reduce.inc $(SOURCE_DIR)/q8_packet_dot.inc
$(BUILD_DIR)/q8_packet.o: $(Q8_PACKET_SOURCE)
	$(CC) $(CFLAGS) $(Q8_PACKET_FLAGS) -c $< -o $@
q8-packet-host: $(BUILD_DIR)/q8_packet_host
	$(BUILD_DIR)/q8_packet_host
$(BUILD_DIR)/q8_packet_host: $(Q8_PACKET_SOURCE)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined $(Q8_PACKET_FLAGS) $< -o $@ -lm

q8_reduce_test.z64: $(BUILD_DIR)/q8_reduce_test.elf
q8_reduce_test.z64: N64_ROM_TITLE = "T64 Q8 Reducer"
q8_reduce_test.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_reduce_test.elf: $(BUILD_DIR)/q8_reduce_test.o \
    $(BUILD_DIR)/rsp_wfmt_q8_block.o $(BUILD_DIR)/rsp_wfmt_q8_pre.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs.o
$(BUILD_DIR)/q8_reduce_test.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_reduce_test.o: $(SOURCE_DIR)/q8_block_test.c $(SOURCE_DIR)/q8_reduce_bench.inc \
    $(BUILD_DIR)/q8_band_generated.h
	$(CC) $(CFLAGS) -DQ8_PREINTERLEAVED -DQ8_REDUCE -I$(BUILD_DIR) -c $< -o $@
q8_reduce_padded_test.z64: $(BUILD_DIR)/q8_reduce_padded_test.elf
q8_reduce_padded_test.z64: N64_ROM_TITLE = "T64 Q8 Count Padded"
q8_reduce_padded_test.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_reduce_padded_test.elf: $(BUILD_DIR)/q8_reduce_padded_test.o \
    $(BUILD_DIR)/rsp_wfmt_q8_block.o $(BUILD_DIR)/rsp_wfmt_q8_pre.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs.o
$(BUILD_DIR)/q8_reduce_padded_test.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_reduce_padded_test.o: $(SOURCE_DIR)/q8_block_test.c $(SOURCE_DIR)/q8_reduce_bench.inc \
    $(BUILD_DIR)/q8_band_generated.h
	$(CC) $(CFLAGS) -DQ8_PREINTERLEAVED -DQ8_REDUCE -DQ8_REDUCE_PADDED -I$(BUILD_DIR) -c $< -o $@
q8_reduce_break_test.z64: $(BUILD_DIR)/q8_reduce_break_test.elf
q8_reduce_break_test.z64: N64_ROM_TITLE = "T64 Q8 BREAK IRQ"
q8_reduce_break_test.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_reduce_break_test.elf: $(BUILD_DIR)/q8_reduce_break_test.o \
    $(BUILD_DIR)/rsp_wfmt_q8_block.o $(BUILD_DIR)/rsp_wfmt_q8_pre.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs.o
$(BUILD_DIR)/q8_reduce_break_test.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_reduce_break_test.o: $(SOURCE_DIR)/q8_block_test.c $(SOURCE_DIR)/q8_reduce_bench.inc \
    $(BUILD_DIR)/q8_band_generated.h
	$(CC) $(CFLAGS) -DQ8_PREINTERLEAVED -DQ8_REDUCE -DQ8_REDUCE_PADDED -DQ8_REDUCE_BREAK -I$(BUILD_DIR) -c $< -o $@

Q8_PI_PIPE_FLAGS = -DQ8_PREINTERLEAVED -DQ8_REDUCE -DQ8_REDUCE_PADDED -DQ8_REDUCE_BREAK -DQ8_PI_PIPE
Q8_PI_PIPE_SOURCE = $(SOURCE_DIR)/q8_block_test.c $(SOURCE_DIR)/q8_reduce_bench.inc \
    $(SOURCE_DIR)/q8_pi_pipe_bench.inc

q8_pi_pipe_test.z64: N64_ROM_TITLE = "T64 Q8 PI Pipeline"
q8_pi_pipe_image_c_test.z64: N64_ROM_TITLE = "T64 Q8 PI C Mode6"
q8_pi_pipe_dense_test.z64: N64_ROM_TITLE = "T64 Q8 Dense PI C"
q8_pi_pipe_checkpoint_test.z64: N64_ROM_TITLE = "T64 Q8 PI Checkpoint"
q8_pi_pipe_checkpoint_text_test.z64: N64_ROM_TITLE = "T64 Q8 CP Text"
q8_pi_pipe_checkpoint_text_test.z64: $(SOURCE_DIR)/Makefile
q8_pi_pipe_checkpoint_period_test.z64: N64_ROM_TITLE = "T64 Q8 CP Period"
q8_pi_pipe_checkpoint_tile_test.z64: N64_ROM_TITLE = "T64 Q8 CP Tile"
q8_pi_pipe_checkpoint_tile_clear_test.z64: N64_ROM_TITLE = "T64 Q8 CP Clear"
q8_pi_pipe_checkpoint_tile_lean_test.z64: N64_ROM_TITLE = "T64 Q8 CP Lean"
q8_pi_pipe_resident_test.z64: N64_ROM_TITLE = "T64 Q8 Resident"
Q8_PERIOD_ROMS = q8_pi_pipe_checkpoint_period_test.z64 q8_pi_pipe_checkpoint_tile_test.z64 \
    q8_pi_pipe_checkpoint_tile_clear_test.z64 q8_pi_pipe_checkpoint_tile_lean_test.z64 q8_pi_sd_mixed_test.z64 \
    q8_pi_pipe_resident_test.z64
q8_pi_sd_mixed_test.z64: N64_ROM_TITLE = "T64 Q8 SD Mixed"
# The full packet carrier reuses the dense PI harness and links only local RSP sources.
Q8_FULL_PACKET_FLAGS = $(Q8_PI_PIPE_FLAGS) -DQ8_PI_PIPE_TUNED -DQ8_PI_PIPE_DENSE \
    -DQ8_PI_PIPE_CHECKPOINT -DQ8_PI_PIPE_PERIOD -DQ8_PI_PIPE_TILE -DQ8_PI_PIPE_TILE_LEAN \
    -DQ8_PI_PIPE_RESIDENT -DQ8_PI_PIPE_FULL_HEAD -DQ8_FULL_PACKET
Q8_FULL_PACKET_SOURCE = $(Q8_PI_PIPE_SOURCE) $(SOURCE_DIR)/q8_pi_pipe_dense.inc \
    $(SOURCE_DIR)/q8_pi_pipe_mode6.inc $(SOURCE_DIR)/q8_packet_dot.inc $(SOURCE_DIR)/q8_full_packet_tiles.inc
.PHONY: q8-full-packet q8-full-packet-host
q8-full-packet: $(BUILD_DIR)/q8_full_packet.z64
$(BUILD_DIR)/q8_full_packet.z64: N64_ROM_TITLE = "T64 Q8 Full Packet"
$(BUILD_DIR)/q8_full_packet.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_full_packet.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_full_packet.ld \
    $(subst -Tn64.ld,-T$(BUILD_DIR)/q8_pi_fixed_slots.ld,$(N64_LDFLAGS))
$(BUILD_DIR)/q8_full_packet.z64: $(BUILD_DIR)/q8_full_packet.elf $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(N64_SYM) $(filter %.elf,$^) $(filter %.elf,$^).sym
	$(N64_OBJCOPY) --strip-all $(filter %.elf,$^) $(filter %.elf,$^).stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $(filter %.elf,$^).stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $(filter %.elf,$^).stripped \
	    --align 8 $(filter %.elf,$^).sym --offset 520192 $(filter %.bin,$^)
	python3 $(SOURCE_DIR)/export_q8_pi_pipe.py --full-head $(filter %.bin,$^) --verify-rom $@
$(BUILD_DIR)/q8_full_packet.elf: $(BUILD_DIR)/q8_full_packet.o $(BUILD_DIR)/rsp_wfmt_q8_full_slices.o \
    $(BUILD_DIR)/rsp_wfmt_q8_full_packet.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
    $(BUILD_DIR)/t64_status_romfs_text.o $(BUILD_DIR)/q8_pi_fixed_slots.ld $(SOURCE_DIR)/q8_full_packet.ld
$(BUILD_DIR)/q8_full_packet.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/rsp_wfmt_q8_full_slices.o $(BUILD_DIR)/rsp_wfmt_q8_full_packet.o: $(SOURCE_DIR)/rsp_wfmt_q8_issue.S
$(BUILD_DIR)/q8_full_packet.o: $(Q8_FULL_PACKET_SOURCE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(Q8_FULL_PACKET_FLAGS) -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8fullpkt27\" -c $< -o $@
q8-full-packet-host: $(BUILD_DIR)/q8_full_packet_host $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(BUILD_DIR)/q8_full_packet_host
$(BUILD_DIR)/q8_full_packet_host: $(Q8_FULL_PACKET_SOURCE)
	@mkdir -p $(@D)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined $(filter-out -DQ8_PI_PIPE_TUNED,$(Q8_FULL_PACKET_FLAGS)) \
	    -DPIPE_HOST_ROM=\"$(BUILD_DIR)/q8_pi_pipe_full_head.bin\" $< -o $@ -lm

.PHONY: q8-packet-fixed
q8-packet-fixed: $(BUILD_DIR)/q8_packet_fixed.z64
$(BUILD_DIR)/q8_packet_fixed.z64: N64_ROM_TITLE = "T64 Q8 Packet Fixed"
$(BUILD_DIR)/q8_packet_fixed.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_packet_fixed.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_full_packet.ld \
    $(subst -Tn64.ld,-T$(BUILD_DIR)/q8_packet_fixed_slots.ld,$(N64_LDFLAGS))
$(BUILD_DIR)/q8_packet_fixed.z64: $(BUILD_DIR)/q8_packet_fixed.elf $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(N64_SYM) $(filter %.elf,$^) $(filter %.elf,$^).sym
	$(N64_OBJCOPY) --strip-all $(filter %.elf,$^) $(filter %.elf,$^).stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $(filter %.elf,$^).stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $(filter %.elf,$^).stripped \
	    --align 8 $(filter %.elf,$^).sym --offset 520192 $(filter %.bin,$^)
	python3 $(SOURCE_DIR)/export_q8_pi_pipe.py --full-head $(filter %.bin,$^) --verify-rom $@
$(BUILD_DIR)/q8_packet_fixed.elf: $(BUILD_DIR)/q8_packet_fixed.o $(BUILD_DIR)/rsp_wfmt_q8_full_slices.o \
    $(BUILD_DIR)/rsp_wfmt_q8_full_packet.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
    $(BUILD_DIR)/t64_status_romfs_text.o $(BUILD_DIR)/q8_packet_fixed_slots.ld $(SOURCE_DIR)/q8_full_packet.ld
$(BUILD_DIR)/q8_packet_fixed.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_packet_fixed.o: $(Q8_FULL_PACKET_SOURCE) $(SOURCE_DIR)/q8_packet_fixed_tiles.inc
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(Q8_FULL_PACKET_FLAGS) -DQ8_PACKET_FIXED -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8fixed27\" -c $< -o $@

$(BUILD_DIR)/q8_packet_fixed_slots.ld: $(BUILD_DIR)/q8_pi_fixed_slots.ld $(SOURCE_DIR)/q8_packet_fixed_text.awk
	awk -f $(SOURCE_DIR)/q8_packet_fixed_text.awk $< >$@

Q8_PACKET_RETRY_FLAGS = $(Q8_FULL_PACKET_FLAGS) -DQ8_PACKET_RETRY
Q8_PACKET_RETRY_SOURCE = $(Q8_FULL_PACKET_SOURCE) $(SOURCE_DIR)/q8_packet_retry_tiles.inc
.PHONY: q8-packet-retry q8-packet-retry-host
q8-packet-retry: $(BUILD_DIR)/q8_packet_retry.z64
$(BUILD_DIR)/q8_packet_retry.z64: N64_ROM_TITLE = "T64 Q8 Packet Retry"
$(BUILD_DIR)/q8_packet_retry.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_packet_retry.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_packet_retry.ld \
    $(subst -Tn64.ld,-T$(BUILD_DIR)/q8_pi_fixed_slots.ld,$(N64_LDFLAGS))
$(BUILD_DIR)/q8_packet_retry.z64: $(BUILD_DIR)/q8_packet_retry.elf $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(N64_SYM) $(filter %.elf,$^) $(filter %.elf,$^).sym
	$(N64_OBJCOPY) --strip-all $(filter %.elf,$^) $(filter %.elf,$^).stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $(filter %.elf,$^).stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $(filter %.elf,$^).stripped \
	    --align 8 $(filter %.elf,$^).sym --offset 520192 $(filter %.bin,$^)
	python3 $(SOURCE_DIR)/export_q8_pi_pipe.py --full-head $(filter %.bin,$^) --verify-rom $@
$(BUILD_DIR)/q8_packet_retry.elf: $(BUILD_DIR)/q8_packet_retry.o $(BUILD_DIR)/rsp_wfmt_q8_full_packet.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs_text.o \
    $(BUILD_DIR)/q8_pi_fixed_slots.ld $(SOURCE_DIR)/q8_packet_retry.ld
$(BUILD_DIR)/q8_packet_retry.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_packet_retry.o: $(Q8_PACKET_RETRY_SOURCE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(Q8_PACKET_RETRY_FLAGS) -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8retry27\" -c $< -o $@
q8-packet-retry-host: $(BUILD_DIR)/q8_packet_retry_host $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(BUILD_DIR)/q8_packet_retry_host
$(BUILD_DIR)/q8_packet_retry_host: $(Q8_PACKET_RETRY_SOURCE)
	@mkdir -p $(@D)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined $(filter-out -DQ8_PI_PIPE_TUNED,$(Q8_PACKET_RETRY_FLAGS)) \
	    -DPIPE_HOST_ROM=\"$(BUILD_DIR)/q8_pi_pipe_full_head.bin\" $< -o $@ -lm

# Retry carrier with the prior full-packet hot data placement and original retry code.
.PHONY: q8-packet-layout
q8-packet-layout: $(BUILD_DIR)/q8_packet_layout.z64
$(BUILD_DIR)/q8_packet_layout.z64: N64_ROM_TITLE = "T64 Q8 Packet Layout"
$(BUILD_DIR)/q8_packet_layout.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_packet_layout.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_packet_layout.ld \
    $(subst -Tn64.ld,-T$(BUILD_DIR)/q8_packet_layout_slots.ld,$(N64_LDFLAGS))
$(BUILD_DIR)/q8_packet_layout.z64: $(BUILD_DIR)/q8_packet_layout.elf $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(N64_SYM) $(filter %.elf,$^) $(filter %.elf,$^).sym
	$(N64_OBJCOPY) --strip-all $(filter %.elf,$^) $(filter %.elf,$^).stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $(filter %.elf,$^).stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $(filter %.elf,$^).stripped \
	    --align 8 $(filter %.elf,$^).sym --offset 520192 $(filter %.bin,$^)
	python3 $(SOURCE_DIR)/export_q8_pi_pipe.py --full-head $(filter %.bin,$^) --verify-rom $@
$(BUILD_DIR)/q8_packet_layout.elf: $(BUILD_DIR)/q8_packet_layout.o $(BUILD_DIR)/rsp_wfmt_q8_full_packet.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs_text.o \
    $(BUILD_DIR)/q8_packet_layout_slots.ld $(SOURCE_DIR)/q8_packet_layout.ld
$(BUILD_DIR)/q8_packet_layout.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_packet_layout.o: $(Q8_PACKET_RETRY_SOURCE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(Q8_PACKET_RETRY_FLAGS) -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8layt27\" -c $< -o $@
$(BUILD_DIR)/q8_packet_layout_slots.ld: $(BUILD_DIR)/q8_pi_fixed_slots.ld $(SOURCE_DIR)/q8_packet_layout_bss.awk
	awk -f $(SOURCE_DIR)/q8_packet_layout_bss.awk $< >$@

# Compare the fixed checkpoint, return-value retry and out-of-line retry paths.
.PHONY: q8-packet-path
q8-packet-path: $(BUILD_DIR)/q8_packet_path.z64
$(BUILD_DIR)/q8_packet_path.z64: N64_ROM_TITLE = "T64 Q8 Packet Path"
$(BUILD_DIR)/q8_packet_path.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_packet_path.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_packet_path.ld \
    $(subst -Tn64.ld,-T$(BUILD_DIR)/q8_pi_fixed_slots.ld,$(N64_LDFLAGS))
$(BUILD_DIR)/q8_packet_path.z64: $(BUILD_DIR)/q8_packet_path.elf $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(N64_SYM) $(filter %.elf,$^) $(filter %.elf,$^).sym
	$(N64_OBJCOPY) --strip-all $(filter %.elf,$^) $(filter %.elf,$^).stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $(filter %.elf,$^).stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $(filter %.elf,$^).stripped \
	    --align 8 $(filter %.elf,$^).sym --offset 520192 $(filter %.bin,$^)
	python3 $(SOURCE_DIR)/export_q8_pi_pipe.py --full-head $(filter %.bin,$^) --verify-rom $@
$(BUILD_DIR)/q8_packet_path.elf: $(BUILD_DIR)/q8_packet_path.o $(BUILD_DIR)/rsp_wfmt_q8_full_packet.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs_text.o \
    $(BUILD_DIR)/q8_pi_fixed_slots.ld $(SOURCE_DIR)/q8_packet_path.ld
$(BUILD_DIR)/q8_packet_path.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_packet_path.o: $(Q8_PACKET_RETRY_SOURCE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(Q8_PACKET_RETRY_FLAGS) -DQ8_PACKET_PATH -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8path27\" -c $< -o $@

.PHONY: q8-packet-scope
q8-packet-scope: $(BUILD_DIR)/q8_packet_scope.z64
$(BUILD_DIR)/q8_packet_scope.z64: N64_ROM_TITLE = "T64 Q8 Packet Scope"
$(BUILD_DIR)/q8_packet_scope.z64: N64_ROM_SAVETYPE =
$(BUILD_DIR)/q8_packet_scope.z64: N64_LDFLAGS := -T$(SOURCE_DIR)/q8_packet_scope.ld \
    $(subst -Tn64.ld,-T$(BUILD_DIR)/q8_pi_fixed_slots.ld,$(N64_LDFLAGS))
$(BUILD_DIR)/q8_packet_scope.z64: $(BUILD_DIR)/q8_packet_scope.elf $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(N64_SYM) $(filter %.elf,$^) $(filter %.elf,$^).sym
	$(N64_OBJCOPY) --strip-all $(filter %.elf,$^) $(filter %.elf,$^).stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $(filter %.elf,$^).stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $(filter %.elf,$^).stripped \
	    --align 8 $(filter %.elf,$^).sym --offset 520192 $(filter %.bin,$^)
	python3 $(SOURCE_DIR)/export_q8_pi_pipe.py --full-head $(filter %.bin,$^) --verify-rom $@
$(BUILD_DIR)/q8_packet_scope.elf: $(BUILD_DIR)/q8_packet_scope.o $(BUILD_DIR)/rsp_wfmt_q8_full_packet.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status_romfs_text.o \
    $(BUILD_DIR)/q8_pi_fixed_slots.ld $(SOURCE_DIR)/q8_packet_scope.ld
$(BUILD_DIR)/q8_packet_scope.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/q8_packet_scope.o: $(Q8_PACKET_RETRY_SOURCE) $(SOURCE_DIR)/q8_packet_scope.inc
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(Q8_PACKET_RETRY_FLAGS) -DQ8_PACKET_PATH -DQ8_PACKET_SCOPE -UT64_BUILD_SHA -DT64_BUILD_SHA=\"q8scope27\" -c $< -o $@

$(Q8_PERIOD_ROMS): Q8_PIPE_EXPORT_FLAGS = --period
Q8_FULL_HEAD_ROMS = q8_pi_pipe_full_head_test.z64 q8_pi_pipe_full_resident_test.z64
q8_pi_pipe_full_head_test.z64: N64_ROM_TITLE = "T64 Q8 Full Head"
q8_pi_pipe_full_resident_test.z64: N64_ROM_TITLE = "T64 Q8 Full Res"
$(Q8_FULL_HEAD_ROMS): Q8_PIPE_EXPORT_FLAGS = --full-head
Q8_CHECKPOINT_ROMS = q8_pi_pipe_checkpoint_test.z64 q8_pi_pipe_checkpoint_text_test.z64 $(Q8_PERIOD_ROMS) $(Q8_FULL_HEAD_ROMS)
Q8_CHECKPOINT_ELFS = $(addprefix $(BUILD_DIR)/,$(Q8_CHECKPOINT_ROMS:.z64=.elf))
# ld processes the INSERT script before the SDK's complete script.
Q8_RELOCATED_ROMS = q8_pi_sd_mixed_test.z64 q8_pi_pipe_full_resident_test.z64
$(filter-out $(Q8_RELOCATED_ROMS),$(Q8_CHECKPOINT_ROMS)): N64_LDFLAGS := -T$(SOURCE_DIR)/q8_pi_checkpoint.ld $(N64_LDFLAGS)
Q8_CLEAR_ROMS = q8_pi_pipe_checkpoint_tile_clear_test.z64 q8_pi_pipe_checkpoint_tile_lean_test.z64 $(Q8_FULL_HEAD_ROMS) q8_pi_sd_mixed_test.z64 q8_pi_pipe_resident_test.z64
$(Q8_CLEAR_ROMS): N64_LDFLAGS := -T$(SOURCE_DIR)/q8_pi_tile_clear.ld $(N64_LDFLAGS)
# Match the clear control's reducer address after the lean link shrinks the preceding sections.
q8_pi_pipe_checkpoint_tile_lean_test.z64: N64_LDFLAGS := --defsym=q8_pi_reduce_gap=0x100 $(N64_LDFLAGS)
$(Q8_FULL_HEAD_ROMS): N64_LDFLAGS := --defsym=q8_pi_reduce_gap=0x100 $(N64_LDFLAGS)
# The larger links need the fixed PI slots below the relocated main segment.
$(Q8_RELOCATED_ROMS): N64_LDFLAGS := $(subst -Tn64.ld,-T$(BUILD_DIR)/q8_pi_fixed_slots.ld,$(N64_LDFLAGS))
q8_pi_sd_mixed_test.z64: N64_LDFLAGS := --defsym=q8_pi_reduce_gap=0x5e0 $(N64_LDFLAGS)
$(BUILD_DIR)/q8_pi_fixed_slots.ld: $(N64_LIBDIR)/n64.ld $(SOURCE_DIR)/Makefile
	@mkdir -p $(@D)
	awk '/^[[:space:]]*\.text 0x80000400/ { \
	    print "    .q8_pi_slots 0x8002f000 (NOLOAD) : { KEEP(*(.q8_pi_slots)) } :NONE"; \
	    print "    ASSERT(SIZEOF(.q8_pi_slots) == 0x35000, \"mixed PI slot geometry changed\")"; \
	} { gsub(/0x80000400/, "0x80064000"); print }' $< >$@
Q8_DENSE_ROMS = q8_pi_pipe_dense_test.z64 q8_pi_pipe_checkpoint_test.z64 q8_pi_pipe_checkpoint_text_test.z64
$(Q8_DENSE_ROMS): Q8_PIPE_EXPORT_FLAGS = --dense
Q8_PIPE_SCREENSHOT_ROMS = q8_pi_pipe_test.z64 q8_pi_pipe_image_c_test.z64 q8_pi_pipe_dense_test.z64 q8_pi_pipe_checkpoint_test.z64
Q8_PIPE_ROMS = q8_pi_pipe_test.z64 q8_pi_pipe_image_c_test.z64 $(Q8_DENSE_ROMS) $(Q8_PERIOD_ROMS) $(Q8_FULL_HEAD_ROMS)
Q8_PIPE_ELFS = $(addprefix $(BUILD_DIR)/,$(Q8_PIPE_ROMS:.z64=.elf))
$(Q8_PIPE_ROMS): N64_ROM_SAVETYPE =
q8_pi_pipe_test.z64 q8_pi_pipe_image_c_test.z64: $(BUILD_DIR)/q8_pi_pipe.bin
$(Q8_DENSE_ROMS): $(BUILD_DIR)/q8_pi_pipe_dense.bin
$(Q8_PERIOD_ROMS): $(BUILD_DIR)/q8_pi_pipe_period.bin $(SOURCE_DIR)/Makefile
$(Q8_FULL_HEAD_ROMS): $(BUILD_DIR)/q8_pi_pipe_full_head.bin $(SOURCE_DIR)/Makefile
$(Q8_PIPE_ROMS): %.z64: $(BUILD_DIR)/%.elf
	$(N64_SYM) $(filter %.elf,$^) $(filter %.elf,$^).sym
	$(N64_OBJCOPY) --strip-all $(filter %.elf,$^) $(filter %.elf,$^).stripped
	$(N64_ELFCOMPRESS) -o $(BUILD_DIR) -c 0 $(filter %.elf,$^).stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $(filter %.elf,$^).stripped \
	    --align 8 $(filter %.elf,$^).sym \
	    --offset 520192 $(filter %.bin,$^)
	python3 $(SOURCE_DIR)/export_q8_pi_pipe.py $(Q8_PIPE_EXPORT_FLAGS) $(filter %.bin,$^) --verify-rom $@
Q8_PIPE_LINK_SUPPORT = $(BUILD_DIR)/rsp_wfmt_q8_block.o $(BUILD_DIR)/rsp_wfmt_q8_pre.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
$(addprefix $(BUILD_DIR)/,$(Q8_PIPE_SCREENSHOT_ROMS:.z64=.elf)): %.elf: %.o $(Q8_PIPE_LINK_SUPPORT) $(BUILD_DIR)/t64_status_romfs.o
$(BUILD_DIR)/q8_pi_pipe_checkpoint_text_test.elf: $(BUILD_DIR)/q8_pi_pipe_checkpoint_test.o \
    $(Q8_PIPE_LINK_SUPPORT) $(BUILD_DIR)/t64_status_romfs_text.o
$(addprefix $(BUILD_DIR)/,$(Q8_PERIOD_ROMS:.z64=.elf) $(Q8_FULL_HEAD_ROMS:.z64=.elf)): %.elf: %.o \
    $(Q8_PIPE_LINK_SUPPORT) $(BUILD_DIR)/t64_status_romfs_text.o
$(addprefix $(BUILD_DIR)/,$(Q8_RELOCATED_ROMS:.z64=.elf)): $(BUILD_DIR)/q8_pi_fixed_slots.ld
$(BUILD_DIR)/q8_pi_pipe_resident_test.elf $(BUILD_DIR)/q8_pi_pipe_full_resident_test.elf: $(BUILD_DIR)/rsp_q8_resident.o
$(BUILD_DIR)/rsp_q8_resident.o: $(SOURCE_DIR)/../q8_sd_overlap/rsp_q8_resident.S $(SOURCE_DIR)/rsp_q8_dot.inc
$(Q8_PIPE_ELFS): LDFLAGS += --wrap=debug_assert_func_f
$(Q8_CHECKPOINT_ELFS): $(SOURCE_DIR)/q8_pi_checkpoint.ld
$(addprefix $(BUILD_DIR)/,$(Q8_CLEAR_ROMS:.z64=.elf)): $(SOURCE_DIR)/q8_pi_tile_clear.ld
$(BUILD_DIR)/q8_pi_pipe_test.o: $(Q8_PI_PIPE_SOURCE)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(Q8_PI_PIPE_FLAGS) -c $< -o $@
$(BUILD_DIR)/q8_pi_pipe_image_c_test.o: $(Q8_PI_PIPE_SOURCE) $(SOURCE_DIR)/q8_pi_pipe_mode6.inc \
    $(SOURCE_DIR)/../common/t64_pi_profile.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(Q8_PI_PIPE_FLAGS) -DQ8_PI_PIPE_TUNED -c $< -o $@
$(BUILD_DIR)/q8_pi_pipe_checkpoint_test.o: Q8_CHECKPOINT_FLAG = -DQ8_PI_PIPE_CHECKPOINT
Q8_PERIOD_FLAGS = -DQ8_PI_PIPE_CHECKPOINT -DQ8_PI_PIPE_PERIOD
$(BUILD_DIR)/q8_pi_pipe_checkpoint_period_test.o: Q8_CHECKPOINT_FLAG = $(Q8_PERIOD_FLAGS)
$(BUILD_DIR)/q8_pi_pipe_checkpoint_tile_test.o: Q8_CHECKPOINT_FLAG = $(Q8_PERIOD_FLAGS) -DQ8_PI_PIPE_TILE
$(BUILD_DIR)/q8_pi_pipe_checkpoint_tile_clear_test.o: Q8_CHECKPOINT_FLAG = $(Q8_PERIOD_FLAGS) -DQ8_PI_PIPE_TILE -DQ8_PI_PIPE_TILE_CLEAR
Q8_TILE_LEAN_FLAGS = $(Q8_PERIOD_FLAGS) -DQ8_PI_PIPE_TILE -DQ8_PI_PIPE_TILE_LEAN
$(BUILD_DIR)/q8_pi_pipe_checkpoint_tile_lean_test.o: Q8_CHECKPOINT_FLAG = $(Q8_TILE_LEAN_FLAGS) -DQ8_PI_PIPE_TILE_CLEAR
Q8_RESIDENT_FLAGS = $(Q8_TILE_LEAN_FLAGS) -DQ8_PI_PIPE_RESIDENT
$(BUILD_DIR)/q8_pi_pipe_resident_test.o: Q8_CHECKPOINT_FLAG = $(Q8_RESIDENT_FLAGS) -DQ8_PI_PIPE_TILE_CLEAR
Q8_SD_MIXED_FLAGS = $(Q8_TILE_LEAN_FLAGS) -DQ8_PI_PIPE_SD_MIXED
$(BUILD_DIR)/q8_pi_sd_mixed_test.o: Q8_CHECKPOINT_FLAG = $(Q8_SD_MIXED_FLAGS) -DQ8_PI_PIPE_TILE_CLEAR
Q8_FULL_HEAD_FLAGS = $(Q8_TILE_LEAN_FLAGS) -DQ8_PI_PIPE_FULL_HEAD
$(BUILD_DIR)/q8_pi_pipe_full_head_test.o: Q8_CHECKPOINT_FLAG = $(Q8_FULL_HEAD_FLAGS) -DQ8_PI_PIPE_TILE_CLEAR
Q8_FULL_RESIDENT_FLAGS = $(Q8_FULL_HEAD_FLAGS) -DQ8_PI_PIPE_RESIDENT
$(BUILD_DIR)/q8_pi_pipe_full_resident_test.o: Q8_CHECKPOINT_FLAG = $(Q8_FULL_RESIDENT_FLAGS) -DQ8_PI_PIPE_TILE_CLEAR
Q8_DENSE_OBJECTS = q8_pi_pipe_dense_test.o q8_pi_pipe_checkpoint_test.o $(Q8_PERIOD_ROMS:.z64=.o) $(Q8_FULL_HEAD_ROMS:.z64=.o)
$(addprefix $(BUILD_DIR)/,$(Q8_DENSE_OBJECTS)): $(Q8_PI_PIPE_SOURCE) $(SOURCE_DIR)/q8_pi_pipe_mode6.inc \
    $(SOURCE_DIR)/q8_pi_pipe_dense.inc $(SOURCE_DIR)/../common/t64_pi_profile.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(Q8_PI_PIPE_FLAGS) -DQ8_PI_PIPE_TUNED -DQ8_PI_PIPE_DENSE $(Q8_CHECKPOINT_FLAG) -c $< -o $@
$(BUILD_DIR)/q8_pi_pipe.bin: $(SOURCE_DIR)/export_q8_pi_pipe.py $(SOURCE_DIR)/export_q8_band.py
	@mkdir -p $(dir $@)
	python3 $< $@
$(BUILD_DIR)/q8_pi_pipe_dense.bin: $(SOURCE_DIR)/export_q8_pi_pipe.py $(SOURCE_DIR)/export_q8_band.py
	@mkdir -p $(dir $@)
	python3 $< --dense $@
$(BUILD_DIR)/q8_pi_pipe_period.bin: $(SOURCE_DIR)/export_q8_pi_pipe.py $(SOURCE_DIR)/export_q8_band.py
	@mkdir -p $(dir $@)
	python3 $< --period $@
$(BUILD_DIR)/q8_pi_pipe_full_head.bin: $(SOURCE_DIR)/export_q8_pi_pipe.py $(SOURCE_DIR)/export_q8_band.py
	@mkdir -p $(dir $@)
	python3 $< --full-head $@

.PHONY: q8-pi-pipe-host q8-pi-pipe-dense-host q8-pi-pipe-checkpoint-host q8-pi-pipe-period-host q8-pi-pipe-tile-host q8-pi-pipe-tile-lean-host q8-pi-full-head-host q8-pi-full-resident-host q8-pi-sd-mixed-host q8-pi-pipe-resident-host
q8-pi-pipe-host: $(BUILD_DIR)/q8_pi_pipe_host $(BUILD_DIR)/q8_pi_pipe.bin
	$(BUILD_DIR)/q8_pi_pipe_host
$(BUILD_DIR)/q8_pi_pipe_host: $(Q8_PI_PIPE_SOURCE)
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined $(Q8_PI_PIPE_FLAGS) $< -o $@ -lm
q8-pi-pipe-dense-host: $(BUILD_DIR)/q8_pi_pipe_dense_host $(BUILD_DIR)/q8_pi_pipe_dense.bin
	$(BUILD_DIR)/q8_pi_pipe_dense_host
q8-pi-pipe-checkpoint-host: $(BUILD_DIR)/q8_pi_pipe_checkpoint_host $(BUILD_DIR)/q8_pi_pipe_dense.bin
	$(BUILD_DIR)/q8_pi_pipe_checkpoint_host
q8-pi-pipe-period-host: $(BUILD_DIR)/q8_pi_pipe_period_host $(BUILD_DIR)/q8_pi_pipe_period.bin
	$(BUILD_DIR)/q8_pi_pipe_period_host
q8-pi-pipe-tile-host: $(BUILD_DIR)/q8_pi_pipe_tile_host $(BUILD_DIR)/q8_pi_pipe_period.bin
	$(BUILD_DIR)/q8_pi_pipe_tile_host
q8-pi-pipe-tile-lean-host: $(BUILD_DIR)/q8_pi_pipe_tile_lean_host $(BUILD_DIR)/q8_pi_pipe_period.bin
	$(BUILD_DIR)/q8_pi_pipe_tile_lean_host
q8-pi-pipe-resident-host: $(BUILD_DIR)/q8_pi_pipe_resident_host $(BUILD_DIR)/q8_pi_pipe_period.bin
	$(BUILD_DIR)/q8_pi_pipe_resident_host
$(BUILD_DIR)/q8_pi_pipe_resident_host: Q8_CHECKPOINT_FLAG = $(Q8_RESIDENT_FLAGS)
q8-pi-full-head-host: $(BUILD_DIR)/q8_pi_pipe_full_head_host $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(BUILD_DIR)/q8_pi_pipe_full_head_host
$(BUILD_DIR)/q8_pi_pipe_full_head_host: Q8_CHECKPOINT_FLAG = $(Q8_FULL_HEAD_FLAGS)
q8-pi-full-resident-host: $(BUILD_DIR)/q8_pi_pipe_full_resident_host $(BUILD_DIR)/q8_pi_pipe_full_head.bin
	$(BUILD_DIR)/q8_pi_pipe_full_resident_host
$(BUILD_DIR)/q8_pi_pipe_full_resident_host: Q8_CHECKPOINT_FLAG = $(Q8_FULL_RESIDENT_FLAGS)
$(BUILD_DIR)/q8_pi_pipe_checkpoint_host: Q8_CHECKPOINT_FLAG = -DQ8_PI_PIPE_CHECKPOINT
$(BUILD_DIR)/q8_pi_pipe_period_host: Q8_CHECKPOINT_FLAG = $(Q8_PERIOD_FLAGS)
$(BUILD_DIR)/q8_pi_pipe_tile_host: Q8_CHECKPOINT_FLAG = $(Q8_PERIOD_FLAGS) -DQ8_PI_PIPE_TILE
$(BUILD_DIR)/q8_pi_pipe_tile_lean_host: Q8_CHECKPOINT_FLAG = $(Q8_TILE_LEAN_FLAGS)
q8-pi-sd-mixed-host: $(BUILD_DIR)/q8_pi_sd_mixed_host $(BUILD_DIR)/q8_pi_pipe_period.bin
	$(BUILD_DIR)/q8_pi_sd_mixed_host
$(BUILD_DIR)/q8_pi_sd_mixed_host: Q8_CHECKPOINT_FLAG = $(Q8_SD_MIXED_FLAGS)
Q8_DENSE_HOSTS = q8_pi_pipe_dense_host q8_pi_pipe_checkpoint_host q8_pi_pipe_period_host q8_pi_pipe_tile_host q8_pi_pipe_tile_lean_host q8_pi_pipe_full_head_host q8_pi_sd_mixed_host q8_pi_pipe_resident_host q8_pi_pipe_full_resident_host
$(addprefix $(BUILD_DIR)/,$(Q8_DENSE_HOSTS)): $(Q8_PI_PIPE_SOURCE) $(SOURCE_DIR)/q8_pi_pipe_dense.inc
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined $(Q8_PI_PIPE_FLAGS) -DQ8_PI_PIPE_DENSE $(Q8_CHECKPOINT_FLAG) $< -o $@ -lm

$(BUILD_DIR)/q8_pi_sd_mixed_test.o $(BUILD_DIR)/q8_pi_sd_mixed_host: $(SOURCE_DIR)/q8_pi_sd_mixed.inc

$(BUILD_DIR)/q8_band_generated.h: $(SOURCE_DIR)/export_q8_band.py
	@mkdir -p $(dir $@)
	python3 $< $@
$(BUILD_DIR)/t64_status_romfs.o: $(SOURCE_DIR)/../common/t64_status.c $(SOURCE_DIR)/../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -DT64_STATUS_FONTS_ROMFS -c $< -o $@
$(BUILD_DIR)/t64_status_romfs_text.o: $(SOURCE_DIR)/../common/t64_status.c $(SOURCE_DIR)/../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -c $< -o $@
$(BUILD_DIR)/rsp_wfmt_q8_block.o $(BUILD_DIR)/rsp_wfmt_q8_pre.o: $(SOURCE_DIR)/rsp_q8_dot.inc

test: all $(BUILD_DIR)/test_tile_overlap_host
	python3 predict_pipe.py --check > /dev/null
	python3 test_lowbit.py
	python3 test_capture.py
	$(BUILD_DIR)/test_tile_overlap_host
$(BUILD_DIR)/test_tile_overlap_host: test_tile_overlap.c tile_overlap_math.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I. test_tile_overlap.c -o $@
all: rsp_weight_format_bench.z64
	printf 'NZL' | dd of=rsp_weight_format_bench.z64 bs=1 seek=59 conv=notrunc 2>/dev/null
generate: $(addsuffix .S,$(UCODES))
$(addsuffix .S,$(UCODES)): generate.py
	python3 generate.py
$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES))): $(addsuffix .S,$(UCODES))
rsp_weight_format_bench.z64: $(BUILD_DIR)/rsp_weight_format_bench.elf $(BUILD_DIR)/rsp_weight_format_bench.dfs
$(BUILD_DIR)/rsp_weight_format_bench.dfs: $(BUILD_DIR)/fsroot/weights.bin
$(BUILD_DIR)/fsroot/weights.bin: gen_pi_fixture.py
	@mkdir -p $(dir $@)
	python3 gen_pi_fixture.py $@
$(BUILD_DIR)/rsp_weight_format_bench.elf: $(OBJS)
$(BUILD_DIR)/rsp_weight_format_bench.elf: LDFLAGS += --wrap=debug_assert_func_f
$(BUILD_DIR)/main.o: main.c tile_overlap_math.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(SOURCE_DIR)/../sc64aux.c $(SOURCE_DIR)/../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: $(SOURCE_DIR)/../crash_recovery.c $(SOURCE_DIR)/../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf obj rsp_weight_format_bench.z64 rsp_weight_format_bench.*elf \
	    q8_block_test.z64 q8_preinterleaved_test.z64 q8_reduce_test.z64 q8_reduce_padded_test.z64 \
	    q8_reduce_break_test.z64 $(Q8_PIPE_ROMS) \
	    $(addsuffix .S,$(UCODES))
-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<
