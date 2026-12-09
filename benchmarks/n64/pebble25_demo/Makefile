ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
.DEFAULT_GOAL := all

BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/pebble25_demo

# Cartridge pack and demo text, produced on the Mac by
# scripts/build_pebble_pack.py and scripts/build_pebble_demo_assets.py.
# 1 (default) = route the 6-bit group-64 matvecs of a T64TIL03 pack through the
# RSP tile GEMV v3 overlay (benchmarks/n64/pebble25_rsp_v3); 0 = CPU decode.
PEBBLE_RSP ?= 1
# 1 (default) = the pack uses T64TIL04 records (400 B: FP16 scale tail, header
# bit 4); 0 = T64TIL03 (416 B: FP32 scale tail, header bit 3).  Compile-time
# because the RSP overlay stages one fixed record width.  TIL04 is the console
# default: PHYSICAL 1090.7 ms/token vs 1108.5 on TIL03 (same 160/160 ids).
PEBBLE_TIL04 ?= 1
# 1 = pack carries exact-fit 208-byte short tail records (T64TIL04 flag 32).
PEBBLE_EXACT_FIT ?= 0
# 1 = pack carries the scale arrays outside the records (flag bit 6): the
# guest preloads 16 B/record into RDRAM once and the per-token P1 stream is
# code-only.  Requires an *_ef_sr pack; build with PEBBLE_EXACT_FIT=1.
PEBBLE_SCALES_RESIDENT ?= 0
# 1 = five-bit T64TIL05 records (320 B full / 192 B exact-fit tail, scales
# resident): the RSP five-bit kernel and the guest five-bit record decode.
# Requires PEBBLE_RSP=1; implies TIL04 + EXACT_FIT + SCALES_RESIDENT.
PEBBLE_W5 ?= 0
ifeq ($(PEBBLE_W5),1)
ifeq ($(PEBBLE_RSP),0)
$(error PEBBLE_W5 needs PEBBLE_RSP=1)
endif
PEBBLE_TIL04 := 1
PEBBLE_EXACT_FIT := 1
PEBBLE_SCALES_RESIDENT := 1
endif
# 1 = mixed 4/5-bit T64TIL06 records (flag bit 7): the pack table gives each
# tensor its width; 4-bit records are 256 B full / 128 B exact-fit tail, the
# 5-bit ones keep the TIL05 320/192 B.  Scales are always resident.  The RSP
# overlay selects its entry from the width, so requires PEBBLE_W5=1.
PEBBLE_TIL06 ?= 0
ifeq ($(PEBBLE_TIL06),1)
ifeq ($(PEBBLE_W5),0)
$(error PEBBLE_TIL06 needs PEBBLE_W5=1)
endif
endif
# 1 = per-layer mixed activation digits: tensors selected in PEBBLE_D2_MASK
# run the wide GEMV on two planes (N = h*8192 + m*64) and the RSP skips the
# final pass.  0 = the exact three-digit path (default, bit-identical).
PEBBLE_D2 ?= 0
PEBBLE_D2_MASK ?= 0
# PI DOM1 PWD (read/write pulse width) the guest sets at start; 3 = the
# 5-cycle (5,3,15,0) production default on E3 gateware (22.9 MB/s soak,
# 0 bad words), 4 = the stock 6-cycle (5,4,15,0) for stock gateware.
PEBBLE_PI_PWD ?= 3
# Heap bytes kept for whole-weight residency instead of the PI ring: those
# tensors are read once at boot and the per-token stream skips them.  0 = the
# ring owns all spare heap (pre-residency behaviour).
PEBBLE_RESIDENT_BYTES ?= 0
# 1 = size the attention KV cache to the longest sequence the demo runs and
# give the freed heap to the PI ring (numerically identical; 0 = PEBBLE_MAX_CTX).
PEBBLE_CTX_FIT ?= 0
PEBBLE_CRASH_RESERVE ?= 0
# 1 = use exact wider activation digits and return fused 32-bit dots.
PEBBLE_WIDE ?= 1
# Forward the per-row FP32 scale tails with the wide dots.
PEBBLE_SCALE_DMA ?= $(PEBBLE_WIDE)
# Schedule completed recombine work while waiting on the next weight group.
PEBBLE_PIPELINE ?= $(PEBBLE_SCALE_DMA)
# Fence depth of the cooperative group pipeline.  1 = wait for group g-1,
# submit g, recombine g-1 (historical).  2 = keep two groups in flight so the
# CPU recombines g-2 while the RSP runs g-1 and g; removes the per-group fence
# wait when recombine is the shorter side.  Numerics are unchanged (the
# recombine order is still g ascending).
PEBBLE_PIPE_DEPTH ?= 1
# Pack variable-sized weight groups into the same byte budget.
PEBBLE_PACKED_RING ?= $(PEBBLE_SCALE_DMA)
# 1 = stage the next group and queue its command while the RSP runs the
# previous one and read the one after from the cart (three group buffers);
# 0 = strictly sequential pass (A/B timing).
PEBBLE_RSP_OVERLAP ?= 1
# 1 = at the end of a matvec, read the next tensor's first groups into the
# idle slots (read ahead across matvec boundaries); 0 = start each tensor cold.
PEBBLE_RSP_AHEAD ?= 1
# 1 = stream the token's weight groups through an RDRAM ring in execution
# order, pumped from the CPU-only stretches (conv, scan, norms, recombine);
# static residency is skipped. 0 = the per-matvec cart path of step 0/1.
PEBBLE_STREAM ?= 1
# 1 = fixed-point Mamba2 scan model of the RSP kernel on the CPU (step C
# host gate); 0 = the float scan.
PEBBLE_RSP_SCAN ?= 0
# 1 = Ares A/B: also run the host mode-3 row model on the same rc/Bq/Cq/state
# and log state/dot mismatches against the RSP result (guest mode 3 only).
PEBBLE_SCAN_VERIFY ?= 0
PEBBLE_SCAN_VERIFY_HEADS ?= 114
PEBBLE_SCAN_RSP ?= 1
PEBBLE_RECOMB_SKIP ?= 0
# Calibration probe: 1 = every RSP command (GEMV and scan overlays) returns
# before its kernel/DMA runs.  Timings only; outputs are stale.  Measures the
# CPU-only wall with the RSP service time removed.
PEBBLE_RSP_WORK_SKIP ?= 0
# Calibration probe: 1 = skip the CPU scan prep and activation packing (the
# RSP commands, DMAs and waits stay).  Timings only.
PEBBLE_CPU_WORK_SKIP ?= 0
# Timing probe: 1 = recombine with scale 1.0 (drops the FP16 load/convert
# and one multiply). Wrong numerics; timings only.
PEBBLE_RECOMB_NOSCALE ?= 0
# 1 = exact fixed-point recombine: Q28 integer scale conversion, int64
# dot accumulation across the tensor, one float multiply per row.
PEBBLE_RECOMB_FIXED ?= 0
# 1 = native one-load binary16 scale read + branchless convert (guest:
# lhu; host: the byte reader for portability).  Bit-identical to the
# portable path for exp 1..30, which is every row scale in the packs.
PEBBLE_RECOMB_NATIVE ?= 0
# 1 = branchless binary16 scale conversion in recombine (normal halves only).
PEBBLE_RECOMB_FASTSCALE ?= 0
# 1 = pack x planes once per pipeline slot and reuse (wrong numerics;
# timing probe for the per-group pack cost).
PEBBLE_PACK_PROBE ?= 0
# 1 = per-group tick timeline: RSP fence windows vs CPU recombine windows,
# with the overlap of each recombine under an in-flight RSP fence.
PEBBLE_TIMELINE ?= 0
# 1 = PI-only roofline replay of the real group list before the demo
# (t64-lead 12-07); 0 = the normal demo only.
PEBBLE_ROOFLINE ?= 0
# Pack filename selected by the record-layout flags above.  The directory is
# resolved below from the first location that actually holds that file, so a
# clean Studio checkout (no Mac-Pro share) builds once the pack is generated.
ifeq ($(PEBBLE_RSP),1)
ifeq ($(PEBBLE_W5),1)
ifeq ($(PEBBLE_TIL06),1)
# T64TIL06 mixed 4/5-bit records (set PEBBLE_PACK to the packer's output).
PEBBLE_PACK_FILE := mix45g64_til06_sr.t64p
else
# T64TIL05 five-bit 40-plane records, exact-fit tail, resident scales.
PEBBLE_PACK_FILE := w5g64_til05_sr.t64p
endif
else
ifeq ($(PEBBLE_TIL04),1)
ifeq ($(PEBBLE_EXACT_FIT),1)
ifeq ($(PEBBLE_SCALES_RESIDENT),1)
# T64TIL04 + exact-fit + resident scales (code-only records, flag bit 6).
PEBBLE_PACK_FILE := w6g64_til04_ef_sr.t64p
else
# T64TIL04 + exact-fit short tail (208-byte records, flag bit 5).
PEBBLE_PACK_FILE := w6g64_til04_ef.t64p
endif
else
# T64TIL04 pack (header flag bit 4, 400-byte records with FP16 scales).
PEBBLE_PACK_FILE := w6g64_til04.t64p
endif
else
# T64TIL03 pack (header flag bit 3, 416-byte records with FP32 scales).
PEBBLE_PACK_FILE := w6g64_til03.t64p
endif
endif
else
PEBBLE_PACK_FILE := w6g64.t64p
endif
# Directories searched for $(PEBBLE_PACK_FILE); the first that exists wins.
# An explicit PEBBLE_PACK_DIR (command line or environment) goes first, then a
# repo-relative packs/ tree (run scripts/build_pebble_pack.py --out to fill
# it), then the Mac-Pro share path this build used before.  $(wildcard) is a
# make function expanded at parse time: no shell, no side effects.
PEBBLE_PACK_DIR ?=
PEBBLE_PACK_SEARCH := $(PEBBLE_PACK_DIR) \
	$(dir $(lastword $(MAKEFILE_LIST)))packs \
	$(SOURCE_DIR)/packs \
	$(PROJECT_ROOT)/packs \
	/Volumes/NVM/Tensor64-Private/working/pebble25-pack
# An explicit PEBBLE_PACK (command line or environment) is kept as-is; with
# none set, use the first search directory that actually has the pack.
PEBBLE_PACK ?= $(firstword $(foreach d,$(PEBBLE_PACK_SEARCH),$(wildcard $(d)/$(PEBBLE_PACK_FILE))))
ifeq ($(strip $(PEBBLE_PACK)),)
$(error No $(PEBBLE_PACK_FILE) found in: $(PEBBLE_PACK_SEARCH). Regenerate it with "python3 scripts/build_pebble_pack.py --out <dir>/$(PEBBLE_PACK_FILE)" or set PEBBLE_PACK=<path> / PEBBLE_PACK_DIR=<dir>)
endif
PEBBLE_PROMPTS ?= $(BUILD_DIR)/assets/prompts.bin
PEBBLE_VOCAB ?= $(BUILD_DIR)/assets/vocab.bin
PEBBLE_GEN ?= 20
# 0 = greedy argmax (original); 1 = pb_sample (rep penalty + top-k + temperature)
PEBBLE_SAMPLING ?= 0
# 1 = ban every vocab token whose text contains a backtick (code-fence tokens)
PEBBLE_NO_FENCES ?= 0
# 1 = also log to the emulator ISViewer channel (ares runs); default builds unchanged
PEBBLE_EMU_LOG ?= 0
ROM_BUILD_ID ?= missing

N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
V2_DIR := $(SOURCE_DIR)/../pebble25_rsp_v2
V3_DIR := $(SOURCE_DIR)/../pebble25_rsp_v3
SCAN_DIR := $(SOURCE_DIR)/../pebble25_rsp_scan
CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off \
          -DT64_GUEST=1 -DPEBBLE_GEN_TOKENS=$(PEBBLE_GEN) -DPEBBLE_SAMPLING=$(PEBBLE_SAMPLING) \
          -DPEBBLE_RSP=$(PEBBLE_RSP) -DPEBBLE_WIDE=$(PEBBLE_WIDE) -DPEBBLE_SCALE_DMA=$(PEBBLE_SCALE_DMA) -DPEBBLE_PIPELINE=$(PEBBLE_PIPELINE) -DPEBBLE_PIPE_DEPTH=$(PEBBLE_PIPE_DEPTH) -DPEBBLE_PACKED_RING=$(PEBBLE_PACKED_RING) -DPEBBLE_EMU_LOG=$(PEBBLE_EMU_LOG) -DPEBBLE_NO_FENCES=$(PEBBLE_NO_FENCES) \
          -DPEBBLE_RSP_OVERLAP=$(PEBBLE_RSP_OVERLAP) -DPEBBLE_RSP_AHEAD=$(PEBBLE_RSP_AHEAD) \
          -DPEBBLE_STREAM=$(PEBBLE_STREAM) -DPEBBLE_RSP_SCAN=$(PEBBLE_RSP_SCAN) \
          -DPEBBLE_SCAN_VERIFY=$(PEBBLE_SCAN_VERIFY) -DPEBBLE_SCAN_VERIFY_HEADS=$(PEBBLE_SCAN_VERIFY_HEADS) \
          -DPEBBLE_SCAN_RSP=$(PEBBLE_SCAN_RSP) -DPEBBLE_RECOMB_SKIP=$(PEBBLE_RECOMB_SKIP) \
          -DPEBBLE_RSP_WORK_SKIP=$(PEBBLE_RSP_WORK_SKIP) \
          -DPEBBLE_CPU_WORK_SKIP=$(PEBBLE_CPU_WORK_SKIP) \
          -DPEBBLE_RECOMB_NOSCALE=$(PEBBLE_RECOMB_NOSCALE) \
          -DPEBBLE_RECOMB_FIXED=$(PEBBLE_RECOMB_FIXED) \
          -DPEBBLE_RECOMB_NATIVE=$(PEBBLE_RECOMB_NATIVE) \
          -DPEBBLE_RECOMB_FASTSCALE=$(PEBBLE_RECOMB_FASTSCALE) \
          -DPEBBLE_PACK_PROBE=$(PEBBLE_PACK_PROBE) \
          -DPEBBLE_TIMELINE=$(PEBBLE_TIMELINE) \
          -DPEBBLE_PI_ROOFLINE=$(PEBBLE_ROOFLINE) \
          -DPEBBLE_TIL04=$(PEBBLE_TIL04) -DPEBBLE_EXACT_FIT=$(PEBBLE_EXACT_FIT) \
          -DPEBBLE_D2=$(PEBBLE_D2) -DPEBBLE_D2_MASK=$(PEBBLE_D2_MASK)u \
          -DPEBBLE_PI_PWD=$(PEBBLE_PI_PWD) \
          -DPEBBLE_SCALES_RESIDENT=$(PEBBLE_SCALES_RESIDENT) \
          -DPEBBLE_W5=$(PEBBLE_W5) -DPEBBLE_TIL06=$(PEBBLE_TIL06) \
          -DPEBBLE_RESIDENT_BYTES=$(PEBBLE_RESIDENT_BYTES) \
          -DPEBBLE_CTX_FIT=$(PEBBLE_CTX_FIT) -DPEBBLE_CRASH_RESERVE=$(PEBBLE_CRASH_RESERVE) \
          -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 \
          -DT64_FALCON_STATUS_INDICATOR=0 -DT64_BUILD_SHA='"$(ROM_BUILD_ID)"'
# unset keeps main.c's 900 s demo budget
ifneq ($(PEBBLE_BUDGET_SECONDS),)
CFLAGS += -DPEBBLE_BUDGET_SECONDS=$(PEBBLE_BUDGET_SECONDS)
endif
ifeq ($(PEBBLE_RSP),1)
CFLAGS += -I$(V3_DIR)
RSPASFLAGS += -DPEBBLE_WIDE=$(PEBBLE_WIDE) -DPEBBLE_SCALE_DMA=$(PEBBLE_SCALE_DMA) -DPEBBLE_TIL04=$(PEBBLE_TIL04) -DPEBBLE_EXACT_FIT=$(PEBBLE_EXACT_FIT) -DPEBBLE_D2=$(PEBBLE_D2) -DPEBBLE_SCALES_RESIDENT=$(PEBBLE_SCALES_RESIDENT) -DPEBBLE_W5=$(PEBBLE_W5) -DPEBBLE_TIL06=$(PEBBLE_TIL06) -DPEBBLE_RSP_WORK_SKIP=$(PEBBLE_RSP_WORK_SKIP) -I$(V3_DIR) -I$(BUILD_DIR)/v3
ifeq ($(PEBBLE_RSP_SCAN),3)
CFLAGS += -I$(SCAN_DIR)
endif
endif
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
# libdragon appends -ffast-math; the core's FP32 contract needs IEEE ordered ops.
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

N64_ROM_TITLE = "T64 Pebble 25M demo"

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/pebble_core.o $(BUILD_DIR)/pebble_ops.o \
       $(BUILD_DIR)/pebble_rsp.o $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o \
       $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
ifeq ($(PEBBLE_RSP),1)
OBJS += $(BUILD_DIR)/v3/pebble_v3_wrap.o $(BUILD_DIR)/v3/rsp_pebble_tile_v3.o
ifeq ($(PEBBLE_RSP_SCAN),3)
OBJS += $(BUILD_DIR)/scan/pebble_scan_wrap.o $(BUILD_DIR)/scan/rsp_mamba_scan_v4.o
endif
endif

.PHONY: all assets
all: pebble25_demo.z64

pebble25_demo.z64: $(BUILD_DIR)/pebble25_demo.elf $(BUILD_DIR)/pebble25_demo.dfs

$(BUILD_DIR)/pebble25_demo.elf: $(OBJS)

$(BUILD_DIR)/pebble25_demo.dfs: $(BUILD_DIR)/fsroot/pack.t64p $(BUILD_DIR)/fsroot/prompts.bin $(BUILD_DIR)/fsroot/vocab.bin

$(BUILD_DIR)/fsroot/pack.t64p: $(PEBBLE_PACK)
	@mkdir -p $(dir $@)
	cp $< $@

# Regenerate the demo assets if a clean tree has no obj/assets yet.
$(BUILD_DIR)/assets/prompts.bin $(BUILD_DIR)/assets/vocab.bin: $(PROJECT_ROOT)/scripts/build_pebble_demo_assets.py
	@mkdir -p $(BUILD_DIR)/assets
	python3 $< --out $(BUILD_DIR)/assets

$(BUILD_DIR)/fsroot/prompts.bin: $(PEBBLE_PROMPTS)
	@mkdir -p $(dir $@)
	cp $< $@

$(BUILD_DIR)/fsroot/vocab.bin: $(PEBBLE_VOCAB)
	@mkdir -p $(dir $@)
	cp $< $@

$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/pebble_rsp.o: pebble_rsp.c pebble_rsp.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# RSP tile GEMV v2 (PEBBLE_RSP=1): wrapper + fixed-point math compiled for the
# guest, and the one-overlay-per-bit-width RSPQ objects sliced from the
# validated kernel (same pipeline as pebble25_rsp_v2's Makefile).
$(BUILD_DIR)/v2/pebble_v2_wrap.o: $(V2_DIR)/pebble_v2_wrap.c $(V2_DIR)/pebble_v2_wrap.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2/pebble_v2_coef.o: $(V2_DIR)/pebble_v2_coef.c $(V2_DIR)/pebble_v2_coef.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2/pebble_v2_tile.o: $(V2_DIR)/pebble_v2_tile.c $(V2_DIR)/pebble_v2_tile.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2/pebble_tile_gemv_v2_b4_rspq.inc: $(V2_DIR)/../rsp/pebble_tile_gemv_v2.S $(V2_DIR)/extract_v2_slice.py
	@mkdir -p $(dir $@)
	python3 $(V2_DIR)/extract_v2_slice.py --kernel $< --entry .Lentry4v2 --out $@

$(BUILD_DIR)/v2/pebble_tile_gemv_v2_b5_rspq.inc: $(V2_DIR)/../rsp/pebble_tile_gemv_v2.S $(V2_DIR)/extract_v2_slice.py
	@mkdir -p $(dir $@)
	python3 $(V2_DIR)/extract_v2_slice.py --kernel $< --entry .Lentry5v2 --out $@

$(BUILD_DIR)/v2/pebble_tile_gemv_v2_b6_rspq.inc: $(V2_DIR)/../rsp/pebble_tile_gemv_v2.S $(V2_DIR)/extract_v2_slice.py
	@mkdir -p $(dir $@)
	python3 $(V2_DIR)/extract_v2_slice.py --kernel $< --entry .Lentry6v2 --out $@

# n64.mk's RSP pattern keys the .S off $(SOURCE_DIR); our sources live in
# pebble25_rsp_v2, so replicate its embedding pipeline with explicit recipes.
define rsp_obj_recipe
	@mkdir -p $(dir $@)
	set -e; \
	FILENAME="$(notdir $(basename $@))"; \
	SYMPREFIX="$(subst .,_,$(subst /,_,$(basename $@)))"; \
	TEXTSECTION="$(basename $@).text"; \
	DATASECTION="$(basename $@).data"; \
	BINARY="$(basename $@).elf"; \
	echo "    [RSP] $<"; \
	$(N64_CC) $(RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -Wl,-Map=$(BUILD_DIR)/$(notdir $(basename $@)).map -o $@ $<; \
	mv "$@" $$BINARY; \
	$(N64_OBJCOPY) -O binary -j .text $$BINARY $$TEXTSECTION.bin; \
	$(N64_OBJCOPY) -O binary -j .data $$BINARY $$DATASECTION.bin; \
	$(N64_OBJCOPY) -I binary -O elf32-bigmips -B mips4300 \
		--redefine-sym _binary_$${SYMPREFIX}_text_bin_start=$${FILENAME}_text_start \
		--redefine-sym _binary_$${SYMPREFIX}_text_bin_end=$${FILENAME}_text_end \
		--redefine-sym _binary_$${SYMPREFIX}_text_bin_size=$${FILENAME}_text_size \
		--set-section-alignment .data=8 \
		--rename-section .text=.data $$TEXTSECTION.bin $$TEXTSECTION.o; \
	$(N64_OBJCOPY) -I binary -O elf32-bigmips -B mips4300 \
		--redefine-sym _binary_$${SYMPREFIX}_data_bin_start=$${FILENAME}_data_start \
		--redefine-sym _binary_$${SYMPREFIX}_data_bin_end=$${FILENAME}_data_end \
		--redefine-sym _binary_$${SYMPREFIX}_data_bin_size=$${FILENAME}_data_size \
		--set-section-alignment .data=8 \
		--rename-section .text=.data $$DATASECTION.bin $$DATASECTION.o; \
	$(N64_SIZE) -G $$BINARY; \
	$(N64_LD) -relocatable $$TEXTSECTION.o $$DATASECTION.o -o $@; \
	rm $$TEXTSECTION.bin $$DATASECTION.bin $$TEXTSECTION.o $$DATASECTION.o $$BINARY
endef

$(BUILD_DIR)/v3/pebble_v3_wrap.o: $(V3_DIR)/pebble_v3_wrap.c $(V3_DIR)/pebble_v3_wrap.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/v3/rsp_pebble_tile_v3.o: $(V3_DIR)/rsp_pebble_tile_v3.S $(V3_DIR)/pb3_kernel.inc $(V3_DIR)/pb3_wide_kernel.inc
	$(rsp_obj_recipe)

$(BUILD_DIR)/scan/pebble_scan_wrap.o: $(SCAN_DIR)/pebble_scan_wrap.c $(SCAN_DIR)/pebble_scan_wrap.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/scan/rsp_mamba_scan_v4.o: $(SCAN_DIR)/rsp_mamba_scan_v4.S $(PROJECT_ROOT)/benchmarks/n64/rsplib/kernels/mamba_scan_v4.inc
	$(rsp_obj_recipe)

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
