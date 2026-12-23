CC ?= clang
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -Werror
PKG_CONFIG ?= pkg-config
PNG_CFLAGS := $(shell $(PKG_CONFIG) --cflags libpng)
PNG_LIBS := $(shell $(PKG_CONFIG) --libs libpng)
INCLUDES := -Ivendor/mcufont -Ifonts
DEFINES := -DMF_FONT_FILE_NAME=\"font_list.h\"
CORE := renderer.c markdown.c
DECODER := vendor/mcufont/mf_font.c vendor/mcufont/mf_rlefont.c \
           vendor/mcufont/mf_kerning.c

.PHONY: all test demo clean metrics
all: build/t64-md-preview

build:
	mkdir -p build

build/t64-md-preview: $(CORE) $(DECODER) host/preview.c renderer.h fonts/font_list.h fonts/*.c | build
	$(CC) $(CFLAGS) $(INCLUDES) $(DEFINES) $(PNG_CFLAGS) \
	    $(CORE) $(DECODER) host/preview.c -o $@ $(PNG_LIBS)

build/t64-md-test: $(CORE) $(DECODER) tests/test_renderer.c renderer.h fonts/font_list.h fonts/*.c | build
	$(CC) $(CFLAGS) $(INCLUDES) $(DEFINES) \
	    $(CORE) $(DECODER) tests/test_renderer.c -o $@

build/t64-cell-preview: console/preview.c console/t64_cells.h | build
	$(CC) $(CFLAGS) $< -o $@ -lm

build/t64-cell-bake: console/bake.c | build
	$(CC) $(CFLAGS) $< -o $@ $$($(PKG_CONFIG) --cflags --libs freetype2)

build/t64-cell-test: console/test_cells.c console/t64_cells.h | build
	$(CC) $(CFLAGS) $< -o $@ -lm

test: build/t64-md-preview build/t64-md-test build/t64-cell-test
	./build/t64-md-test
	@for face in console/*.i4; do ./build/t64-cell-test < "$$face" || exit 1; done
	python3 -m unittest discover -s tests -p 'test_*.py'
demo: build/t64-md-preview
	./build/t64-md-preview --input samples/showcase.md \
	    --output preview-1920x1080.png --width 1920 --height 1080
metrics: build/t64-md-preview
	size build/t64-md-preview
	wc -lc renderer.c markdown.c vendor/mcufont/*.c

clean:
	rm -rf build preview-*.png
