# Needs beside it: n1_map.h (gen_map.py), rsp_rows.S, rsp_w8.S (gen_w8.py), rsp_pair.S (gen_pair.py), rsp_attn.S (gen_attn.py), inc/fatfs, obj/{options,exact,fast}.inc
N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
N64_CFLAGS += -O3 -fno-schedule-insns -ffp-contract=off
include $(N64_INST)/include/n64.mk
# n64.mk sets -ffast-math; its reciprocal division changes the last bit and breaks the checksums
N64_CFLAGS += -fno-fast-math -ffp-contract=off -fno-math-errno -Wno-unused-function -Wno-unused-variable -Wno-misleading-indentation
N64_CFLAGS += $(N64_CFLAGS_X)
export CPATH := $(CURDIR):$(CURDIR)/inc
all: samptest.z64 demo.z64 demotest.z64 layer.z64 token.z64 romcheck.z64
$(BUILD_DIR)/romcheck.elf: $(BUILD_DIR)/romcheck.o
romcheck.z64: N64_ROM_TITLE = "T64 romcheck"
$(BUILD_DIR)/layer.elf: $(BUILD_DIR)/layer.o
$(BUILD_DIR)/token.elf: $(addprefix $(BUILD_DIR)/,token.o rsp_rows.o rsp_w8.o rsp_pair.o rsp_attn.o)
layer.z64: N64_ROM_TITLE = "T64 N1 layer"
token.z64: N64_ROM_TITLE = "T64 N1 token"
RSPO = $(addprefix $(BUILD_DIR)/,rsp_rows.o rsp_w8.o rsp_pair.o rsp_attn.o)
$(BUILD_DIR)/demo.elf: $(BUILD_DIR)/demo.o $(RSPO)
$(BUILD_DIR)/expcheck.elf: $(BUILD_DIR)/expcheck.o $(RSPO)
SOAK = soak1 soak2 soak3
$(foreach s,$(SOAK),$(eval $(BUILD_DIR)/$(s).elf: $(BUILD_DIR)/$(s).o $(RSPO)))
$(foreach s,$(SOAK),$(eval $(s).z64: N64_ROM_TITLE = "T64 N1 $(s)"))
$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(SOAK))): sampler.h n1.h n1_rsp.h n1_map.h vocab.h demo.c demotest.c
expcheck.z64: N64_ROM_TITLE = "T64 N1 expcheck"
$(BUILD_DIR)/demotest.elf: $(BUILD_DIR)/demotest.o $(RSPO)
$(BUILD_DIR)/samptest.elf: $(BUILD_DIR)/samptest.o $(RSPO)
demo.z64: N64_ROM_TITLE = "Tensor64 N1"
samptest.z64: N64_ROM_TITLE = "T64 N1 samptest"
demotest.z64: N64_ROM_TITLE = "T64 N1 demotest"
# every ROM step5.sh boots carries the soft-reset handler
$(foreach r,demo demotest samptest expcheck $(SOAK),$(eval $(BUILD_DIR)/$(r).elf: $(BUILD_DIR)/sc64aux.o))
$(BUILD_DIR)/sc64aux.o: sc64aux.h
# headers are not tracked by n64.mk here: rebuild on any change
$(BUILD_DIR)/romcheck.o: n1_map.h
$(addprefix $(BUILD_DIR)/,token.o demo.o demotest.o samptest.o layer.o expcheck.o): sampler.h n1.h n1_rsp.h n1_map.h vocab.h demo.c n1_state.h
