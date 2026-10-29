BUILD_DIR=build
N64_ROM_ELFCOMPRESS=0
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE="T64 N3 Playback"
N64_ROM_SAVETYPE=
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
CFLAGS += -I. -DN3_SHORT_BRAM=1
all: n3_packed15_short_bram.z64
n3_packed15_short_bram.z64: build/n3_packed15_short_bram.elf build/fixture.dfs
build/n3_packed15_short_bram.elf: build/main.o
build/main.o: ../../playback_main.c playback_fixture.h sc64_read_adapter.h sd_probe_geometry.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@
build/fixture.dfs: fs/weights.bin
	@mkdir -p build
	$(N64_MKDFS) $@ fs
