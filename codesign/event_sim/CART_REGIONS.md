# From a Tick estimate to cartridge addresses

A simulation can fit the total byte budget and still put a transfer across a reserved region. [cart_regions.py](cart_regions.py) turns the static [early SD schedule](public_tick.py) into a proposed address map. It uses the original placement decisions and does not schedule again.

```sh
python3 -B -m codesign.event_sim.public_tick --early-sd --models smol --contexts 128 --heads 8 > prefix.json
python3 -B -m codesign.event_sim.cart_regions prefix.json
python3 -B -m codesign.event_sim.cart_regions prefix.json --offsets
```

Use an existing prefix file when available. The first command needs the graph tools, including ONNX. The second reports extents and remaining bytes. The third adds an address for every projection transfer. All ranges are half-open byte offsets from cartridge SDRAM base. The producer and reader use different address spaces. The SD list writes a cart offset, while a console PI read uses that offset plus `0x10000000`.

## Where each byte goes

- Keep the live program, fixed assets and any state at the bottom. Reserve whole staging buffers immediately below the 56 MiB USB boundary. Reserve a separate input lookup buffer below those when the embedding is streamed.
- At 56 MiB or less all placements stay below USB. A larger budget assumes a build that actually restricts USB to [56,57) MiB and makes the remaining upper pool available. Stop at 63.875 MiB to keep the top 128 KiB for save and ROM shadow. Reserve additional features such as disk emulation or a debug buffer separately.
- Place each resident projection slab, in request order, in the first pool with space for all of it. A failed placement means that this packing failed. A different order may fit. Reused buffers deliberately share physical addresses across different requests.
- `pi_page_crossings` counts internal 128 KiB boundaries in the projection reads. It excludes the gather and non-projection operations. A loader that issues another PI request on each crossing needs to account for its extra setup work separately. This check changes no timings.

## What can overlap

Image C can execute a previously posted list while PI transfers a different payload. A contiguous request is split into SD jobs of at most 256 sectors of 512 bytes. The ring has 64 entries and leaves one empty. Post and observe the queue at PI idle. An early PI reader needs the completed prefix through its last byte. Reuse the staging region only after the last PI consumer has completed. RSP consumption of the separate RDRAM destination has its own lifetime.

A real build also needs a linked asset map, SD sector placement, bounds on logger activity, actual transfer cuts and a legal publication time for each address. A route that has not yet been predicted or selected cannot identify an expert to load. Extra capacity can only help work whose address is known.

See [the physical overlap explanation](https://studio.scottgoodson.com:15003/t64/reports/console-token-map/prefetch.html) and [the measured guest](../../benchmarks/n64/rsp_weight_format_bench/q8_pi_sd_mixed.inc). The physical test uses independent inputs. Its gain does not transfer directly to a routed model.

Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.43.1
