.DEFAULT_GOAL := tinybrain_answer.z64
BUILD_DIR ?= build
CORE_DIR ?= ../tinybrain
SDK_DIR ?= ..

include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "TinyBrain Native Answer"
N64_ROM_ELFCOMPRESS = 0
CPPFLAGS += -I$(CORE_DIR) -I$(SDK_DIR) -DTB_N64 -DTB_V8 -DTB_CONTEXT=128
CPPFLAGS += -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS
N64_CFLAGS += -O3 -fno-fast-math -ffp-contract=off

OBJECTS = $(addprefix $(BUILD_DIR)/,answer.o sd_reader.o tinybrain.o vocab.o status.o sc64aux.o crash_recovery.o)
$(BUILD_DIR)/tinybrain_answer.elf: LDFLAGS += --wrap=cart_card_rd_dram --wrap=cart_init --wrap=cart_exit --wrap=debug_assert_func_f
$(BUILD_DIR)/tinybrain_answer.elf: $(OBJECTS)
$(BUILD_DIR)/answer.o: answer.c
$(BUILD_DIR)/sd_reader.o: $(CORE_DIR)/sd_reader.c
$(BUILD_DIR)/tinybrain.o: $(CORE_DIR)/tinybrain.c
$(BUILD_DIR)/vocab.o: $(CORE_DIR)/vocab.c
$(BUILD_DIR)/status.o: $(SDK_DIR)/common/t64_status.c
$(BUILD_DIR)/sc64aux.o: $(SDK_DIR)/sc64aux.c
$(BUILD_DIR)/crash_recovery.o: $(SDK_DIR)/crash_recovery.c
$(OBJECTS):
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

tinybrain_answer.z64: $(BUILD_DIR)/tinybrain_answer.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< > $(basename $<).nm

.DELETE_ON_ERROR:
-include $(wildcard $(BUILD_DIR)/*.d)
