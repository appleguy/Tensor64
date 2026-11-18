N64_INST ?= /Users/tech/.local/share/n64-toolchain
export N64_INST
N64_ROM_TITLE = SOL5 softmax probe

BUILD_DIR = build
SOURCE_DIR = .
TARGET = sol5_softmax_probe
OBJECTS = $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/probe_main.o \
	$(BUILD_DIR)/sol5_softmax_rsp.o \
	$(BUILD_DIR)/rsp_sol5_softmax.o

.PHONY: all host-test native clean
all: host-test native

include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

native: $(TARGET).z64

$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS)

HOST_CC ?= cc
HOST_TEST = $(BUILD_DIR)/test_sol5_softmax
HOST_CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off \
	-fno-fast-math -I.

host-test: $(HOST_TEST)
	./$(HOST_TEST)

$(HOST_TEST): test_sol5_softmax.c sol5_softmax_ref.c sol5_softmax_convert.c \
		 sol5_softmax.h sol5_softmax_lut.h | $(BUILD_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -o $@ test_sol5_softmax.c sol5_softmax_ref.c \
		sol5_softmax_convert.c -lm

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR) $(TARGET).z64

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
