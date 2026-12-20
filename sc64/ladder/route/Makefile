N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
export CPATH := $(CURDIR)
all: routebench.z64
$(BUILD_DIR)/routebench.elf: $(addprefix $(BUILD_DIR)/,routebench.o sc64aux.o rsp_route.o)
routebench.z64: N64_ROM_TITLE = "T64 route"
