# Ares Frame Capture

Tools for deterministic, non-intrusive capture of N64 frames from Ares emulator runs.

## Overview

Ares frame capture provides functional and visual verification of N64 ROM execution without taking user focus or requiring manual GUI interaction.

- **Path A (`scripts/ares_frame_grab.py` & `.cpp`)**: Primary headless capture tool. Directly links the local CPU-only Ares library (`libares.a`), steps the emulation frame-by-frame, and decodes the VI (Video Interface) framebuffer from RDRAM into exact PNGs and JSON metadata sidecars.
- **Path B (`scripts/ares_window_grab.py`)**: Fallback capture tool using the Ares GUI renderer and macOS `screencapture -l <window_id>` via a lightweight Swift window query helper. Runs without stealing focus or activating windows.

## What Ares Does and Does NOT Prove

> [!IMPORTANT]
> **Ares is functional and pixel evidence only, NEVER timing evidence.**
> - **What it proves**: Functional correctness, RDRAM framebuffer state, RSP compute / RDP rasterization visual output, numeric stability, and visual regressions across algorithm iterations.
> - **What it does NOT prove**: Hardware timing, cycle counts, RCP DMA pipeline contention, cache misses, or bus stalls. N64 timing claims must always be verified on hardware (e.g. SC64 / Ultra64 hardware tests).

## Frame Definition & VI Scanout

- **Frame Index**: Defined as the vertical-sync / field event count. Each invocation of `cpu.main()` in Ares steps one vertical blank / field interval.
- **Progressive (240p)**: 1 field event corresponds to 1 progressive scan frame (e.g. 160x120 or 320x240).
- **Interlaced (480i)**: N64 interlaced mode sets the `serrate` bit in the VI control register. In 480i mode, two consecutive field events compose the interleaved 640x480 frame. The scanout reader extracts the full active 640x480 buffer from RDRAM corresponding to the scanout origin.
- **Color Depth**:
  - `16 bpp` (VI depth 2): RGBA 5-5-5-1, expanded to RGB888 / RGBA8888.
  - `32 bpp` (VI depth 3): RGBA 8-8-8-8.

## Usage

### Headless Capture (Path A)

```bash
python3 scripts/ares_frame_grab.py <ROM.z64> --frames 64,256,864 --out <OUT_DIR>
```

Options:
- `rom`: Path to N64 `.z64` ROM.
- `--frames`: Comma-separated frame indices to capture (e.g. `64,256,864`).
- `--out`: Directory to write output PNGs and JSON sidecars.
- `--max-frames`: Optional limit on total frames to simulate.
- `--ares`: Optional custom path to Ares repository root.

Outputs:
- `frame_000064.png`: Exact decoded PNG.
- `frame_000064.json`: Metadata sidecar:
  ```json
  {
    "frame": 64,
    "vi": {
      "origin": 131072,
      "width": 640,
      "color_depth": 2,
      "serrate": true,
      "interlace": true,
      "field": 0,
      "x_scale": 1024,
      "y_scale": 1024,
      "h_start": 108,
      "h_end": 748,
      "v_start": 37,
      "v_end": 517
    },
    "render_width": 640,
    "render_height": 480,
    "raw_framebuffer_sha256": "4a7b..."
  }
  ```

### GUI Window Capture (Path B)

```bash
python3 scripts/ares_window_grab.py <ROM.z64> --out <OUT_PNG_OR_DIR> [--delay 3.0]
```

Runs Ares GUI in the background, queries the window ID via CoreGraphics without focus change, captures via `screencapture -x -o -l <id>`, and gracefully terminates the launched process.
