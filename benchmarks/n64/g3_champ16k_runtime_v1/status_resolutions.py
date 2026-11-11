#!/usr/bin/env python3
"""Candidate single-buffer status displays; dimensions are not TV validation.

libdragon trunk e356bf3f56f7: include/display.h resolution_t; src/display.c
lines 145-160, 201-251; src/surface.c surface_alloc (64-byte alignment).
Custom progressive modes, RGBA16, FILTERS_RESAMPLE. The 20x15 character
canvas is a provisional layout budget, not a claim of physical legibility.
"""

FONT = 8
COLUMNS, ROWS = 20, 15
BASELINE = (256, 240)


def bytes_for(width, height):
    if not (0 < width <= 800 and 0 < height <= 720 and width % 4 == 0):
        raise ValueError('invalid libdragon RGBA16 dimensions')
    return width * height * 2


def main():
    baseline = bytes_for(*BASELINE)
    print('width height bytes freed_vs_256x240')
    for width, height in ((160, 120), (192, 120), (192, 144), (256, 240)):
        if width < COLUMNS * FONT or height < ROWS * FONT:
            raise ValueError('candidate does not fit status canvas')
        size = bytes_for(width, height)
        print(width, height, size, baseline - size)


if __name__ == '__main__':
    main()
