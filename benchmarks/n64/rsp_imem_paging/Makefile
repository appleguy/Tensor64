N64_INST ?= /Users/tech/.local/share/n64-toolchain
BUILD_DIR ?= /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro
CC := $(N64_INST)/bin/mips64-elf-gcc
OBJCOPY := $(N64_INST)/bin/mips64-elf-objcopy
OBJDUMP := $(N64_INST)/bin/mips64-elf-objdump
SIZE := $(N64_INST)/bin/mips64-elf-size
RSPFLAGS := -march=mips1 -mabi=32 -Wa,--fatal-warnings -I$(N64_INST)/mips64-elf/include -nostdlib -nostartfiles -Wl,-Tpages.ld
.PHONY: all test
all: $(BUILD_DIR)/pages.elf

$(BUILD_DIR)/pages.elf: rsp_pages.S pages.ld Makefile
	@mkdir -p $(BUILD_DIR)
	$(CC) $(RSPFLAGS) -Wl,-Map=$(BUILD_DIR)/pages.map -o $@ rsp_pages.S
	$(OBJCOPY) -O binary -j .resident $@ $(BUILD_DIR)/resident.bin
	$(OBJCOPY) -O binary -j .page_a $@ $(BUILD_DIR)/page_a.bin
	$(OBJCOPY) -O binary -j .page_b $@ $(BUILD_DIR)/page_b.bin
	$(OBJDUMP) -d $@ > $(BUILD_DIR)/pages.disasm
	$(SIZE) -A $@

test: all
	@test "$$(wc -c < $(BUILD_DIR)/page_a.bin | tr -d ' ')" = 2304
	@test "$$(wc -c < $(BUILD_DIR)/page_b.bin | tr -d ' ')" = 2304
	@if $(CC) $(RSPFLAGS) -DBAD_CROSSREF -o $(BUILD_DIR)/bad-crossref.elf rsp_pages.S > $(BUILD_DIR)/bad-crossref.log 2>&1; then cat $(BUILD_DIR)/bad-crossref.log; exit 1; fi
	@rg -q 'prohibited cross reference' $(BUILD_DIR)/bad-crossref.log
	@if $(CC) $(RSPFLAGS) -DBAD_RESIDENT -o $(BUILD_DIR)/bad-resident.elf rsp_pages.S > $(BUILD_DIR)/bad-resident.log 2>&1; then cat $(BUILD_DIR)/bad-resident.log; exit 1; fi
	@rg -q 'resident overlaps replaceable page' $(BUILD_DIR)/bad-resident.log
	@echo 'PASS: fixed shared VMA; padded page extraction; cross-page relocation and resident overlap rejected (build only)'
