# P0 residency build target (host-only; no console, no SC64, no GPU).
# Verified recipe: N64_INST MUST point at the shared prefix, and the ELF rule must
# list the objects (n64.mk's %.z64 pattern only propagates the ELF prerequisite).
BUILD_DIR = build
include $(N64_INST)/include/n64.mk

all: p0smoke.z64
$(BUILD_DIR)/p0smoke.elf: $(BUILD_DIR)/main.o
