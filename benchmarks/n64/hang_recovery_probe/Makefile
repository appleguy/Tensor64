N64_INST ?= $(HOME)/.local/share/n64-toolchain
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon/toolchain prefix)
endif
export N64_INST

.DEFAULT_GOAL := all
HANG_KIND ?= spin_irq
BUILD_DIR ?= obj_$(HANG_KIND)
OUT_DIR ?= /Volumes/NVM/Tensor64-Private/working/hang_recovery_v2/build
SOURCE_DIR = .
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "Hang Probe $(HANG_KIND)"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
ifeq ($(HANG_KIND),spin_irq)
HANG_KIND_ID = 0
else ifeq ($(HANG_KIND),rsp_spin)
HANG_KIND_ID = 1
else ifeq ($(HANG_KIND),rsp_dma_spin)
HANG_KIND_ID = 2
else ifeq ($(HANG_KIND),pi_dma_loop)
HANG_KIND_ID = 3
else ifeq ($(HANG_KIND),spin_irq_off)
HANG_KIND_ID = 4
else ifeq ($(HANG_KIND),pi_dma_wait)
HANG_KIND_ID = 5
CFLAGS += -DSC64AUX_IRQ_DMA_WAIT_MS=50 -DSC64AUX_IRQ_ID_HANDSHAKE_MS=0
else ifeq ($(HANG_KIND),pi_dma_poll)
HANG_KIND_ID = 6
else ifeq ($(HANG_KIND),pi_dma_gap)
HANG_KIND_ID = 7
else ifeq ($(HANG_KIND),pi_dma_idcheck)
HANG_KIND_ID = 8
CFLAGS += -DSC64AUX_IRQ_DMA_WAIT_MS=0 -DSC64AUX_IRQ_ID_HANDSHAKE_MS=10
else
$(error unsupported HANG_KIND=$(HANG_KIND))
endif
CFLAGS += -DHANG_KIND_ID=$(HANG_KIND_ID)
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

KINDS = spin_irq rsp_spin rsp_dma_spin pi_dma_loop spin_irq_off \
	pi_dma_wait pi_dma_poll pi_dma_gap pi_dma_idcheck
ROM_NAME = hang_probe_$(HANG_KIND)
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
	$(BUILD_DIR)/rsp_hang_spin.o $(BUILD_DIR)/rsp_hang_dma.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean $(addprefix build-,$(KINDS))
all: $(addprefix build-,$(KINDS))

$(addprefix build-,$(KINDS)): build-%:
	$(MAKE) --no-print-directory HANG_KIND=$* BUILD_DIR=obj_$* hang_probe_$*.z64
	@mkdir -p $(OUT_DIR)
	cp hang_probe_$*.z64 $(OUT_DIR)/

$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf
$(BUILD_DIR)/$(ROM_NAME).elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c ../sc64aux.h ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf obj_* *.z64 *.elf *.sym *.stripped


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<