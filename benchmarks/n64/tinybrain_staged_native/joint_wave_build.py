"""A runnable full-memory build, by default with one queued reader per wave.

Same arguments as packed_retention_build.py, which does everything else, plus
--control to leave the reader out and --read-order DESCRIPTION.json (written by
expert_order.py) to read experts from that card area (all Q4 bands, summed on the RSP,
if it was written with --fold: queue_fold.py), and --events to log one
decode token (queue_events.py), and --rsp to route and attend on the RSP
(queue_rsp.py). --sd100 clocks the card at 100 MHz and falls back
to 66.7 after read errors; --sd-phase 4 picks a phase that fails, to test that. --look-gap N leaves N Count
ticks between two looks at a late card read. --landings N gives the queue N RDRAM
buffers of 64 KB (2 or 4 tested; 4 needs the memory --rsp frees) that small blocks
share, --heads N keeps N output blocks of 64 KB in RDRAM, --act-table takes the
activation from a table (activation_table.py), --fast-loops shortens the CPU's float
loops (fast_loops.py), --early N reads up to N packets of guessed experts during
attention (router_hint.py), --pages N takes N pairs of resident slots as card pages of
112 KB (4). --preview LBA scores the output layer in two steps from the card file
there (preview_head.py). --overlap starts each Q4 band's RSP job before the CPU has
finished the band before it (overlap.py). --top-bits LBA scores all rows from two bits a
weight in the cartridge, then the best 32 as shipped (top_bits_head.py; with --heads). --trim
leaves sector padding out of the queue's PI reads (trim_reads.py). --ahead 1 reads the next token's
first attention bands while the preview is scored; 2 also guesses its first experts;
3 makes every layer's guess one expert earlier (start_ahead.py).
--stream N:ADDRESS reads part of that preview from cartridge memory during its scan (stream_head.py).
--check-value compares each V sum of --value-rsp with a double-precision one (with --states: TBDS,V per token).
--states prints eight numbers of each input of the output layer at the end (TBDS,X) and hashes per layer
(TBDS,M: Q, K, V, residual after attention, residual after the experts).
--batch N posts N card reads per stop of the bus where it can (VQ_BATCH).
--sdram-free BYTES (cart_free.py of the layout) prints the memory left empty at the end: TBDS,FREE.
--keep and --last set how many rows the output layer's second and third steps score (1536 and 64).
--cpu-yield none|integer|memory enables foreground worker slices (requires --overlap).
--sd-retry asks a card image that repeats failed reads to do so (sd_card_retry.py).
--head-clock times the parts of the output layer (a line HEADCLOCK a part, after the reply).
--rows-early loads the output layer's rows during the prompt (early_rows.py).
--wide-router packs the routers eight rows at a time, with the same bits.
--keep-angles computes a position's rotation angles once, not once a layer.
--flow multiplies the output matrix one position at a time, the attention's arithmetic behind it (with --beside).
--direct-experts runs the live experts in a plain loop instead of building and checking a plan per layer.
--quick-folds sums the Q6 parts and the attention results two at a time (with --flow).
--value-inline runs the V bands with both sums of a tile inlined (value_rsp2.S, same sums).
--spans N sends up to N neighbouring PI reads as one transfer (pi_spans.py). --count-joins says how many joined, and why others did not.
--alternate-experts runs the prompt's experts by turns, most positions then fewest (with --direct-experts).
--page-order gives the prompt's card pages the turns t64-sim's search found (beside --alternate-experts).
  Both apply to short prompts only; --order-upto A:P sets the most positions computed (29:21).
--down-rsp lets the RSP fetch the activations of the Q6 down blocks (q6_down_rsp.py); --down-fast does so with a
  faster program.
--claim-lines spares the CPU cache work around the RSP's results (cache_claims.py, with --quick-folds).
--opening FILE starts a chat from the stored attention history of its fixed first tokens (fixed_opening.py);
--say-opening prints that history after a reply. --latency N sets the cartridge read latency of weight reads (40).
--bounded-pi bounds quick PI queue waits through prefill only.
--dma-post writes up to four ready SD descriptors per PI DMA while the card is busy.
--say-halt prints where a stopped guest failed.
--rom-preload FILE (with --rows-gaps) uses what the ROM file already put into cartridge memory (rom_preload.py).
--rows-gaps 1|2 reads them, and the preview's cartridge part, while the prompt's matrices leave the card idle (early_rows.py).
--short-chores cuts the norm scaling behind the RSP into three parts (with --flow).
--pair-q4 shares tight Q4 bands across adjacent prompt positions (requires --beside --direct-experts --band-loop).
--q4-fast takes the 79-row pair and the newer single loop (Tensor64/work/q4-deep), same sums.
--band-loop [8|5|2] runs a packed Q4 band as one software pipeline of whole tiles (q4_band*.S, same sums);
the number is how many of a tile's eight groups mask each weight vector by itself.
--quick-exp gives the attention's softmax a short e^z.
--beside runs the CPU's work on each 64 results behind the next RSP job (with --keep-angles).
--prompt-queue reads the prompt's attention blocks through the queue (prompt_attention.py).
--tile-tail lends the second token’s expired activation union to --late during decode.
--slab-pairs unrolls Q4 and Q6 input packing by two. Requires --fast-loops.
--prompt-span keeps one queue across adjacent cold Q, K and V matrices. Requires --prompt-queue --overlap.
--fast-scan unrolls the seven preview score groups and schedules the final scale loads.
--fast-rows reads the output layer's rows with the PI registers written in place.
--short-index keeps the index of the model's bands in 4 bytes an entry (short_index.py).
--two-blocks retains two bands for each expert plus ranked tails. Requires the linked B2 layout
at Tensor64/work/sd-layout/task11-linked-b2.json and a tight, preloaded, eight-page build.
--bands N (with --join) asks the card for at most N bands at a time, so the bus waits less for each.
--history-room lends the unused ends of K and V to attention bands until the history grows.
--late keeps more attention bands in the prompt's memory after the prompt (late_bands.py).
--pack-dense gathers the norms and routers then, for eight more bands. --fit-landings gives the
added landings the length their packets use, for two more. --shift-data N puts N bytes before the data.
--step-gap N inserts N bytes after vq_step in --lean builds.
--value-rsp sums the attention's V bands on the RSP (value_rsp.py); --lean drops the reader's clocks and
links the code that runs for each band together (hot_text.py). --quick starts each PI read from an
interrupt entry of its own (vq_quick in v8_image_c_queue.h); --join lets the card go on from one read into the next (VQ_JOIN there). --prompt ID,ID,... replaces the
compiled prompt; --long lets the reply run to 128 tokens in all. The scratch buffer is the only linked address
baked into the generated guest. The linker supplies it here, so one --scout link
with the stock USB module is a complete image whenever the layout leaves the USB
and save window alone, which packed_retention_build.py checks.
"""
from functools import partial
import json
from pathlib import Path
import re
import sys

import activation_table
import cache_claims
import fast_loops
import queue_events
import queue_fold
import queue_rsp
import router_hint
import hot_text
import late_bands
import overlap
import early_rows
import fixed_opening
import preview_head
import attention_flow
import prompt_attention
import top_bits_head
import short_index
import start_ahead
import stream_head
import tight_bands
import q4_pair
import q6_down_rsp
import trim_reads
import value_rsp
import joint_guest_build as guest
import joint_imem_v8
import joint_wave_v8
import long_reply
import packed_retention_build
import sd_retry
from mixed_direct_build import edit


DESCRIPTION = Path(__file__).resolve().parent / "development/v6/description_v8.json"


def bind_scratch(unit, data):
    if unit.name != "native.c":
        return data
    data, n = re.subn(r"#define JL_SCRATCH_ADDRESS 0x80[0-9a-f]{6}u\n",
                      "#define JL_SCRATCH_ADDRESS ((uintptr_t)scratch.payload)\n", data)
    if n != 1 or re.search(r"\b0x80[0-7][0-9a-f]{5}u\b", data.replace("0x80000000u", "").replace(
            "0x80008000u", "").replace("0x80400000u,", "")):
        raise ValueError("the guest holds a linked address other than its scratch buffer")
    return data


def set_prompt(data, ids):
    """Another prompt of about the same length; the plan does not depend on it."""
    data, n = re.subn(r"JP_PROMPT_TOKENS=\d+,", f"JP_PROMPT_TOKENS={len(ids)},", data)
    data, m = re.subn(r"static const int prompt\[\]=\{[\d,]+\};",
                      "static const int prompt[]={"+",".join(map(str, ids))+"};", data)
    data, k = re.subn(r"unsigned ids\[\d+\];", f"unsigned ids[{len(ids)}];", data)
    data, r = re.subn(r"char ids\[\d+\*6\+1\];", f"char ids[{len(ids)}*6+1];", data)
    if (n, m, k, r) != (1, 1, 1, 1):
        raise ValueError("the prompt moved")
    return data


def count_hits(unit, data, control):
    """The close check expects one controller call per SD read and per hit.

    A band served from the packed RDRAM store makes no call, and neither does a
    resident expert band in the queued reader, which moves it by PI alone.
    """
    if unit.name != "native.c":
        return data
    old = "c->stages+rh.hits+rq.hits+rx_hits"
    if data.count(old) != 1:
        raise ValueError("the close check moved")
    data = data.replace(old, (old if control else old.replace("+rx_hits", ""))+"-jpk_hits")
    at = "static inline int v8_image_c_finish("
    if data.count(at) != 1:
        raise ValueError("the close check moved")
    return data.replace(at, "static unsigned jpk_hits;\n"+at)


VALUES = """        extern struct { double error,size,worst; unsigned rows,off,band; } vf_check;
        keep->rms=(float)__builtin_sqrt(vf_check.error/vf_check.size);
        keep->worst=(float)__builtin_sqrt(vf_check.worst);
        keep->band=vf_check.band;
        keep->off=vf_check.off;
        memset(&vf_check,0,sizeof vf_check);
"""
MARK = """/* Hashes of Q, K, V and the residual after attention and after the experts, for the first positions. */
unsigned tb_marks[36][12][5];
static int position;
static void tb_mark(unsigned row,unsigned layer,unsigned what,const float *x,unsigned n)
{
    const uint32_t *word=(const uint32_t *)x;
    uint32_t h=2166136261u;
    if (position+row>=36u) return;
    for (unsigned i=0;i<n;++i) h=(h^word[i])*16777619u;
    tb_marks[position+row][layer][what]=h;
}
"""
STATES = """struct tb_keep { float x[8],rms,worst; unsigned band,off; } tb_keep[128];
unsigned tb_kept;
static int output_head(const float *x)
{
    if (tb_kept<128u) {
        struct tb_keep *keep=tb_keep+tb_kept++;
        for (unsigned i=0;i<8;++i) keep->x[i]=x[96*i+5];
/*V*/    }
"""
PRINT = """    {
        extern struct tb_keep { float x[8],rms,worst; unsigned band,off; } tb_keep[];
        extern unsigned tb_kept,tb_marks[36][12][5];
        for (unsigned i=0;i<36u*12u;++i) {
            const unsigned *m=tb_marks[i/12][i%12];
            debugf("TBDS,M,at=%u,layer=%u,%08x,%08x,%08x,%08x,%08x\\n",i/12,i%12,m[0],m[1],m[2],m[3],m[4]);
        }
        for (unsigned i=0;i<tb_kept;++i) {
            const struct tb_keep *k=tb_keep+i;
            debugf("TBDS,X,i=%u,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\\n",i,k->x[0],k->x[1],k->x[2],k->x[3],k->x[4],k->x[5],k->x[6],k->x[7]);
            debugf("TBDS,V,i=%u,rms=%.3g,worst=%.3g,band=%u,off=%u\\n",i,k->rms,k->worst,k->band,k->off);
        }
    }
    debugf(TAG ",MEDIA,build=" BUILD """
FREE = """    debugf("TBDS,FREE,rdram=%%u,sdram=%d\\n",(unsigned)(__heap_top-__heap_end));
"""


def main():
    build_flags = sys.argv[1:].copy()
    from first_cpu import option as first_cpu_option
    first_cpu = first_cpu_option()
    original = guest.build.build
    control = "--control" in sys.argv
    if control:
        sys.argv.remove("--control")
    card_retry = "--sd-retry" in sys.argv
    if card_retry:
        sys.argv.remove("--sd-retry")
        if control:
            raise ValueError("--sd-retry needs the wave queue")
        import sd_card_retry
    groupf = "--sd133" in sys.argv
    if groupf:
        sys.argv.remove("--sd133")
        if not card_retry or not {"--sd100", "--quick", "--lean"} <= set(sys.argv) or "--dma-post" in sys.argv:
            raise ValueError("--sd133 needs the lean retry queue with CPU descriptor writes")
        import sd133
    cpu_mode = None
    if "--cpu-yield" in sys.argv:
        at = sys.argv.index("--cpu-yield")
        if at + 1 == len(sys.argv) or sys.argv[at + 1] not in ("none", "integer", "memory"):
            raise ValueError("--cpu-yield takes none, integer or memory")
        cpu_mode = sys.argv[at + 1]
        del sys.argv[at:at + 2]
        if control or "--overlap" not in sys.argv:
            raise ValueError("--cpu-yield requires the queued --overlap build")
        import cpu_yield
    order = None
    if "--read-order" in sys.argv:
        at = sys.argv.index("--read-order")
        order = json.loads(Path(sys.argv[at+1]).read_text())
        del sys.argv[at:at+2]

    import event_ring
    ring_plan = event_ring.selection(sys.argv)      # --event-ring TOKEN:FIRST:CAP, work/grounding/recorder/WIRE.md
    if ring_plan and (control or "--events" in sys.argv or "--overlap" not in sys.argv):
        raise ValueError("--event-ring requires a wave --overlap build and replaces --events")
    events = "--events" in sys.argv
    if events:
        sys.argv.remove("--events")
    phase = 5
    if "--sd-phase" in sys.argv:
        at = sys.argv.index("--sd-phase")
        phase = int(sys.argv[at+1])
        del sys.argv[at:at+2]
    sd100 = "--sd100" in sys.argv
    if sd100:
        sys.argv.remove("--sd100")
    gap = 0
    if "--look-gap" in sys.argv:
        at = sys.argv.index("--look-gap")
        gap = int(sys.argv[at+1])
        del sys.argv[at:at+2]
    landings = 2
    if "--landings" in sys.argv:
        at = sys.argv.index("--landings")
        landings = int(sys.argv[at+1])
        del sys.argv[at:at+2]
    chords = "--act-table" in sys.argv
    if chords:
        sys.argv.remove("--act-table")
    loops = "--fast-loops" in sys.argv
    if loops:
        sys.argv.remove("--fast-loops")
    pages = 4
    if "--pages" in sys.argv:
        at = sys.argv.index("--pages")
        pages = int(sys.argv[at+1])
        del sys.argv[at:at+2]
    early = 0
    if "--early" in sys.argv:
        at = sys.argv.index("--early")
        early = int(sys.argv[at+1])
        del sys.argv[at:at+2]
        if not (loops and "--rsp" in sys.argv):
            raise ValueError("--early needs --rsp and --fast-loops")
    preview = 0
    if "--preview" in sys.argv:
        at = sys.argv.index("--preview")
        preview = int(sys.argv[at+1])
        del sys.argv[at:at+2]
        if not (loops and queue_fold.folded(order)) or "--heads" in sys.argv:
            raise ValueError("--preview needs --fast-loops and a --read-order written with --fold, and takes the place of --heads")
    top = 0
    if "--top-bits" in sys.argv:
        at = sys.argv.index("--top-bits")
        top = int(sys.argv[at+1])
        del sys.argv[at:at+2]
        if preview or not (loops and queue_fold.folded(order) and "--heads" in sys.argv):
            raise ValueError("--top-bits needs --fast-loops, --heads and a --read-order written with --fold")
    ahead = 0
    if "--ahead" in sys.argv:
        at = sys.argv.index("--ahead")
        ahead = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
        if ahead not in (1, 2, 3) or not preview:
            raise ValueError("--ahead takes 1 to 3 and needs --preview")
    stream = None
    if "--stream" in sys.argv:
        at = sys.argv.index("--stream")
        stream = stream_head.parse(sys.argv[at + 1])
        del sys.argv[at:at + 2]
        if not ahead:
            raise ValueError("--stream needs --ahead")
    if "--fit-landings" in sys.argv:
        sys.argv.remove("--fit-landings")
        joint_wave_v8.FIT = 55296
    if "--value-inline" in sys.argv:
        sys.argv.remove("--value-inline")
        value_rsp.WORDS = "value_rsp2_words.inc"
    if "--spans" in sys.argv:
        at = sys.argv.index("--spans")
        joint_wave_v8.SPAN = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    if "--count-joins" in sys.argv:
        sys.argv.remove("--count-joins")
        joint_wave_v8.COUNT_JOINS = True
    if "--shift-data" in sys.argv:
        at = sys.argv.index("--shift-data")
        late_bands.SHIFT = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    if "--pack-dense" in sys.argv:
        sys.argv.remove("--pack-dense")
        late_bands.DENSE = True
    late = "--late" in sys.argv
    if late:
        sys.argv.remove("--late")
    history = "--history-room" in sys.argv
    if history:
        sys.argv.remove("--history-room")
        if not ahead or not late or control or "--keep-two" in sys.argv or "--say-opening" in sys.argv:
            raise ValueError("--history-room requires --ahead and --late with the ordinary wave scratch layout")
    value = "--value-rsp" in sys.argv
    if value:
        sys.argv.remove("--value-rsp")
        if "--overlap" not in sys.argv:
            raise ValueError("--value-rsp needs --overlap")
    lean = "--lean" in sys.argv
    if lean:
        sys.argv.remove("--lean")
    step_gap = 0
    if "--step-gap" in sys.argv:
        at = sys.argv.index("--step-gap")
        step_gap = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
        if not lean or step_gap < 0 or step_gap % 32:
            raise ValueError("--step-gap needs --lean and a nonnegative multiple of 32")
    batch = 1
    if "--batch" in sys.argv:
        at = sys.argv.index("--batch")
        batch = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
        if batch not in (2, 3, 4):
            raise ValueError("--batch takes 2, 3 or 4")
    check = "--check-value" in sys.argv
    if check:
        sys.argv.remove("--check-value")
    show = "--states" in sys.argv
    if show:
        sys.argv.remove("--states")
    spare = None
    if "--sdram-free" in sys.argv:
        at = sys.argv.index("--sdram-free")
        spare = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    if "--head-clock" in sys.argv:
        sys.argv.remove("--head-clock")
        preview_head.CLOCK = True
    wide_router = "--wide-router" in sys.argv
    if wide_router:
        sys.argv.remove("--wide-router")
    say_halt = "--say-halt" in sys.argv
    if say_halt:
        sys.argv.remove("--say-halt")
    keep_angles = "--keep-angles" in sys.argv
    if keep_angles:
        sys.argv.remove("--keep-angles")
    beside = "--beside" in sys.argv
    if beside:
        sys.argv.remove("--beside")
    say_opening = "--say-opening" in sys.argv
    if say_opening:
        sys.argv.remove("--say-opening")
    opening = None
    if "--opening" in sys.argv:
        at = sys.argv.index("--opening")
        opening = json.loads(Path(sys.argv[at+1]).read_text())
        del sys.argv[at:at+2]
    latency = None
    if "--latency" in sys.argv:
        at = sys.argv.index("--latency")
        latency = int(sys.argv[at+1])
        del sys.argv[at:at+2]
    band_loop = 0
    pair_q4 = "--pair-q4" in sys.argv
    if pair_q4:
        sys.argv.remove("--pair-q4")
    if "--band-loop" in sys.argv:
        at = sys.argv.index("--band-loop")
        band_loop = int(sys.argv[at+1]) if sys.argv[at+1:at+2] and sys.argv[at+1].isdigit() else 8
        del sys.argv[at:at+1+(sys.argv[at+1:at+2] == [str(band_loop)])]
    q4_fast = "--q4-fast" in sys.argv
    if q4_fast:
        sys.argv.remove("--q4-fast")
        if band_loop != 5:
            raise ValueError("--q4-fast replaces the loops of --band-loop 5")
        band_loop = "fast"
    alternate = "--alternate-experts" in sys.argv
    if alternate:
        sys.argv.remove("--alternate-experts")
    order_upto = attention_flow.ORDER_UPTO
    if "--order-upto" in sys.argv:
        at = sys.argv.index("--order-upto")
        order_upto = tuple(int(v) for v in sys.argv[at+1].split(":"))
        del sys.argv[at:at+2]
    page_order = "--page-order" in sys.argv
    if page_order:
        sys.argv.remove("--page-order")
    down_fast = "--down-fast" in sys.argv
    if down_fast:
        sys.argv.remove("--down-fast")
        if "--down-rsp" in sys.argv:
            raise ValueError("--down-fast replaces --down-rsp")
    down_rsp = "--down-rsp" in sys.argv
    if down_rsp:
        sys.argv.remove("--down-rsp")
    down_guard = "--down-guard" in sys.argv
    if down_guard:
        sys.argv.remove("--down-guard")
    claim = "--claim-lines" in sys.argv
    if claim:
        sys.argv.remove("--claim-lines")
    short = "--short-chores" in sys.argv
    if short:
        sys.argv.remove("--short-chores")
    folds = "--quick-folds" in sys.argv
    if folds:
        sys.argv.remove("--quick-folds")
    direct = "--direct-experts" in sys.argv
    if direct:
        sys.argv.remove("--direct-experts")
    flow = "--flow" in sys.argv
    if flow:
        sys.argv.remove("--flow")
    quick_exp = "--quick-exp" in sys.argv
    if quick_exp:
        sys.argv.remove("--quick-exp")
    prompt_queue = "--prompt-queue" in sys.argv
    if prompt_queue:
        sys.argv.remove("--prompt-queue")
    tile_tail = "--tile-tail" in sys.argv
    if tile_tail:
        sys.argv.remove("--tile-tail")
        if not late or control:
            raise ValueError("--tile-tail needs --late with the ordinary wave scratch layout")
    slab_pairs = "--slab-pairs" in sys.argv
    if slab_pairs:
        sys.argv.remove("--slab-pairs")
        if not loops:
            raise ValueError("--slab-pairs needs --fast-loops")
    prompt_span = "--prompt-span" in sys.argv
    if prompt_span:
        sys.argv.remove("--prompt-span")
        if not prompt_queue or "--overlap" not in sys.argv:
            raise ValueError("--prompt-span needs --prompt-queue and --overlap")
    rows_gaps = 0
    if "--rows-gaps" in sys.argv:
        at = sys.argv.index("--rows-gaps")
        rows_gaps = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    two_blocks = "--two-blocks" in sys.argv
    if two_blocks:
        sys.argv.remove("--two-blocks")
    rom_preload = None
    if "--rom-preload" in sys.argv:
        at = sys.argv.index("--rom-preload")
        rom_preload = Path(sys.argv[at + 1])
        del sys.argv[at:at + 2]
        if not rows_gaps:
            raise ValueError("--rom-preload needs --rows-gaps")
    if two_blocks:
        from two_blocks import PAGE_BYTES_RELEASED
        if not rom_preload or control or not tight_bands.tight(order) or pages!=6:
            raise ValueError("--two-blocks needs ROM preload, tight bands and eight wave pages")
        if spare is not None:
            spare += PAGE_BYTES_RELEASED

    rows_early = "--rows-early" in sys.argv
    if rows_early:
        sys.argv.remove("--rows-early")
    fast_scan = "--fast-scan" in sys.argv
    if fast_scan:
        sys.argv.remove("--fast-scan")
        if not preview:
            raise ValueError("--fast-scan requires --preview")
    if "--fast-rows" in sys.argv:
        sys.argv.remove("--fast-rows")
        preview_head.FAST = True
    for option, name in (("--keep", "KEEP"), ("--last", "LAST")):
        if option in sys.argv:
            at = sys.argv.index(option)
            setattr(preview_head, name, int(sys.argv[at + 1]))
            del sys.argv[at:at + 2]
    short = "--short-index" in sys.argv
    if short:
        sys.argv.remove("--short-index")
    quick = "--quick" in sys.argv
    if quick:
        sys.argv.remove("--quick")
    bound_pi = "--bounded-pi" in sys.argv
    dma_post = "--dma-post" in sys.argv
    if dma_post:
        sys.argv.remove("--dma-post")
        if not quick:
            raise ValueError("--dma-post needs --quick")
    if bound_pi:
        sys.argv.remove("--bounded-pi")
        if not quick:
            raise ValueError("--bounded-pi needs --quick")
    join = "--join" in sys.argv
    if join:
        sys.argv.remove("--join")
    bands = 4
    if "--bands" in sys.argv:
        at = sys.argv.index("--bands")
        bands = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
        if bands not in (1, 2, 4) or not join:
            raise ValueError("--bands takes 1, 2 or 4 and needs --join")
    brief_test = 0
    if "--brief-test" in sys.argv:          # 1: the reader's check with a forced delay; 2: the same with the old check
        at = sys.argv.index("--brief-test")
        brief_test = int(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    trim = "--trim" in sys.argv
    if trim:
        sys.argv.remove("--trim")
    lag = "--overlap" in sys.argv
    if lag:
        sys.argv.remove("--overlap")
        if not early:
            raise ValueError("--overlap needs --early")
    heads = 0
    if "--heads" in sys.argv:
        at = sys.argv.index("--heads")
        heads = int(sys.argv[at+1])
        del sys.argv[at:at+2]
    prompt = None
    if "--prompt" in sys.argv:
        at = sys.argv.index("--prompt")
        prompt = [int(i) for i in sys.argv[at+1].split(",")]
        del sys.argv[at:at+2]
    long = "--long" in sys.argv
    if long:
        sys.argv.remove("--long")
        if not prompt:
            raise ValueError("--long needs --prompt")
    rsp = "--rsp" in sys.argv
    if rsp:
        sys.argv.remove("--rsp")
    groups = "--att-groups" in sys.argv
    if groups:
        sys.argv.remove("--att-groups")
        if not (flow and folds and rsp and beside and prompt_queue and history):
            raise ValueError("--att-groups needs the ax-link1184 attention path")

    first = long_reply.FIRST + (len(opening["ids"]) if opening else 0)
    fold = queue_fold.folded(order)
    tight = tight_bands.tight(order)
    if pair_q4 and not (band_loop and beside and direct):
        raise ValueError("--pair-q4 needs --band-loop, --beside and --direct-experts")
    if band_loop and not tight:
        raise ValueError("--band-loop needs a --tight card area")
    if tight and not (trim and lag):
        raise ValueError("a --tight card area needs --trim and --overlap")
    packed = json.loads(DESCRIPTION.read_text()) if fold else None
    v12 = bool(order and order["read_area"].get("v12"))
    if v12 and not (tight and value and prompt_queue and not control):
        raise ValueError("a --v12 card needs --value-rsp --prompt-queue and the wave queue")

    def build(*, adapt, **kwargs):
        def source(unit, data):
            data = count_hits(unit, bind_scratch(unit, adapt(unit, data)), control)
            data = data if control else joint_wave_v8.apply(unit, data, order, landings, heads, pages)
            data = queue_rsp.apply(unit, data) if rsp else data
            data = queue_fold.apply(unit, data, packed, order) if fold else data
            data = activation_table.apply(unit, data) if chords else data
            data = fast_loops.apply(unit, data) if loops else data
            data = router_hint.apply(unit, data, early) if early else data
            data = preview_head.apply(unit, data, preview, stream) if preview else data
            if fast_scan and unit.name == "packed_kernels.c":
                words = (queue_rsp.KERNEL / "preview_scan_fast_words.inc").read_text()
                start = data.index("static const _Alignas(16) uint32_t pv_scan_words[")
                end = data.index("};", start) + 2
                data = data[:start] + words + data[end:]
            data = early_rows.apply(unit, data, preview) if rows_early else data
            data = prompt_attention.apply(unit, data) if prompt_queue else data
            data = prompt_attention.keep_angles(data) if keep_angles and unit.name == "tinybrain.c" else data
            data = prompt_attention.say_halt(data) if say_halt and unit.name == "native.c" else data
            data = prompt_attention.say_fault(data) if say_halt and unit.name == "tinybrain.c" else data
            data = "#define TB_PK_RT_WIDE 1\n" + data if wide_router and unit.name == "packed_kernels.c" else data
            data = top_bits_head.apply(unit, data, top) if top else data
            data = overlap.apply(unit, data, events) if lag else data
            data = prompt_attention.beside(unit, data) if beside else data
            data = attention_flow.apply(unit, data) if flow else data
            data = attention_flow.direct_experts(unit, data) if direct else data
            data = attention_flow.alternate_experts(unit, data, order_upto[0]) if alternate else data
            data = attention_flow.page_order(unit, data, order_upto[1], bool(opening)) if page_order else data
            data = attention_flow.quick_folds(unit, data) if folds else data
            data = attention_flow.short_chores(unit, data) if short else data
            data = cache_claims.apply(unit, data) if claim else data
            data = q6_down_rsp.apply(unit, data, down_fast, down_guard) if down_rsp or down_fast else data
            data = prompt_attention.quick_exp(data) if quick_exp and unit.name == "tinybrain.c" else data
            data = start_ahead.apply(unit, data, ahead) if ahead else data
            data = stream_head.apply(unit, data, stream) if stream else data
            data = early_rows.gaps(data, preview, rows_gaps == 2, stream) if rows_gaps and unit.name == "native.c" else data
            data = late_bands.apply(unit, data) if late else data
            data = value_rsp.apply(unit, data, check, v12) if value else data
            data = hot_text.apply(unit, data) if lean else data
            if trim and unit.name == "native.c":
                data = trim_reads.last_word(trim_reads.native(data))
                data = data if brief_test == 2 else trim_reads.brief(data)
                data = trim_reads.late(data) if brief_test else data
                data = trim_reads.alone(data) if brief_test == 2 else data
            data = tight_bands.apply(unit, data, band_loop) if tight else data
            data = q4_pair.apply(unit, data, q4_fast) if pair_q4 else data
            data = cache_claims.inputs(unit, data) if claim else data
            data = first_cpu(unit, data)
            if sd100 and unit.name == "native.c":
                data = sd_retry.apply(data, phase)
            if spare is not None and unit.name == "native.c":
                data = edit(data, '    debugf(TAG ",MEDIA,build=" BUILD ', FREE % spare + '    debugf(TAG ",MEDIA,build=" BUILD ')
            if bands != 4 and unit.name == "native.c":
                data = f"#define VS_JOIN {bands}\n" + data
            if show and unit.name == "native.c":
                data = edit(data, "    debugf(TAG \",MEDIA,build=\" BUILD ", PRINT)
            if show and unit.name == "tinybrain.c":
                # Each mark sits where the late work of its matrix has ended: attention_flow.py's output
                # matrix ends in the flow, the experts' sums end with the combine loop.
                data = edit(data, "    late_run();\n    if (attention) jva_close();\n",
                            "    late_run();\n"
                            "    if (role==V8_ATTN_Q || role==V8_ATTN_K || role==V8_ATTN_V)\n"
                            "        for (unsigned i=first;i<count;i++) tb_mark(i,layer,role==V8_ATTN_Q ? 0 : role==V8_ATTN_K ? 1 : 2,jobs[i].out,rows);\n"
                            "    if (role==V8_ATTN_O)\n"
                            "        for (unsigned i=first;i<count;i++) tb_mark(i,layer,3,tile[i].residual,D);\n"
                            "    if (attention) jva_close();\n")
                data = edit(data, "static int project_matrix(unsigned layer,enum v8_role role,unsigned expert_id,", MARK +
                            "static int project_matrix(unsigned layer,enum v8_role role,unsigned expert_id,")
                data = edit(data, "    jva_close();\n    ++measured.drains;\n    return 0;\nfault:\n    jva_abort();\n",
                            "    jva_close();\n    for (int t = 0; t < count; ++t) tb_mark(t,layer,3,tile[t].residual,D);\n"
                            "    ++measured.drains;\n    return 0;\nfault:\n    jva_abort();\n")
                data = edit(data, "        if (sum_done[t] != D / 64) fl_combine(s->residual, s->ffn.result[0], s->ffn.prob, D);\n",
                            "        if (sum_done[t] != D / 64) fl_combine(s->residual, s->ffn.result[0], s->ffn.prob, D);\n"
                            "        tb_mark(t,layer,4,s->residual,D);\n")
                data = edit(data, "static int output_head(const float *x)\n{\n", STATES.replace("/*V*/", VALUES if check else ""))
            if batch != 1 and unit.name == "native.c":
                data = f"#define VQ_BATCH {batch}u\n" + data
            if join and unit.name == "native.c":
                data = "#define VQ_JOIN 0x1000u\n" + data
            if quick and unit.name == "native.c":
                data = "#define VQ_QUICK 1\n" + data
                if dma_post:
                    data = "#define VQ_DMA_POST 1\n" + data
            if gap and unit.name == "native.c":
                data = f"#define VQ_LOOK_GAP {gap}u\n" + data
            if prompt and unit.name == "native.c":
                data = set_prompt(data, prompt[:first] if long else prompt)
            if long and unit.name == "native.c":
                data = long_reply.apply(data, len(prompt[:first]), hint=bool(early),
                                        rest=prompt[first:])
            data = fixed_opening.apply(unit, data, opening) if opening else data
            if tile_tail:
                import tile_union
                data = tile_union.apply(unit, data)
            if slab_pairs:
                import slab_pairs as packing
                data = packing.apply(unit, data, 2)
            if prompt_span:
                import qkv_queue
                data = qkv_queue.apply(unit, data)
            data = fixed_opening.say(unit, data) if say_opening else data
            if history:
                import history_room
                data = history_room.apply(unit, data)
            if groups and unit.name == "packed_kernels.c":
                import att_groups
                data = att_groups.apply(data)
            if say_halt and unit.name == "tinybrain.c":
                data = prompt_attention.say_places(data)
            if joint_wave_v8.SPAN > 1 and unit.name == "native.c":
                data = edit(data, "        if (first<0 || first>=TB_VOCAB) bad=4;\n",
                            "        if (first<0 || first>=TB_VOCAB) bad=4;\n        vq_spans=VQ_SPAN;\n")
                data = joint_wave_v8.pi_spans.report(data) if joint_wave_v8.COUNT_JOINS else data
            if bound_pi and unit.name == "native.c":
                import bounded_pi
                data = bounded_pi.apply(data)
            if latency is not None:
                data = data.replace("V8C_PWD0=0x000f0028u", f"V8C_PWD0=0x000f{latency:04x}u")
            if ring_plan:
                data = event_ring.apply(unit, data, ring_plan)
            data = queue_events.apply(unit, data) if events else data
            data = sd_card_retry.apply(unit, data) if card_retry else data
            data = cpu_yield.apply(unit, data, cpu_mode, tight) if cpu_mode else data
            if rom_preload and unit.name == "native.c":
                import rom_preload as preload

                rows = preview_head.ROW_SECTORS
                emit = preload.apply
                if two_blocks:
                    from two_blocks import apply as emit
                data = emit(data, rom_preload, [[preview, rows, preload.rows_place(data)],
                            [preview + rows, stream[0]*stream_head.PACKET//512, stream[1]]])
            if groupf and unit.name == "native.c":
                data = sd133.apply(data)
            return data
        before = kwargs.pop("prepare_embed")

        def prepare(*args):
            before(*args)
            if rsp:
                if groups:
                    queue_rsp.assemble_router(*args)
                    queue_rsp.assemble_payload(*args, "attention",
                        (queue_rsp.KERNEL.parent / "tinybrain_staged_native/att_groups.S").read_text(),
                        "dadfd7aaefb60167d235bb99cc6154ecc60766e94492ebf76897673f4e9fe011")
                else:
                    queue_rsp.prepare(*args)
            if fold:
                queue_fold.prepare(*args)
        kwargs["prepare_embed"] = prepare
        if lean:
            kwargs["link_inputs"] = partial(hot_text.link, base=kwargs.get("link_inputs"),
                                            step_gap=step_gap, tail=groupf)
        if not short:
            return original(adapt=source, **kwargs)
        name = "v8_lookup_generated.h"
        header = guest.build.EXTRA[name]
        guest.build.EXTRA[name] = short_index.compact(header)
        try:
            return original(adapt=source, **kwargs)
        finally:
            guest.build.EXTRA[name] = header

    guest.build.build = build
    linked = joint_imem_v8.verify_backing
    if fold:
        joint_imem_v8.verify_backing = queue_fold.verify(linked)
    try:
        packed_retention_build.main()
    finally:
        guest.build.build = original
        joint_imem_v8.verify_backing = linked

    try:        # a memory map beside the ROM; its failure never fails the build
        import linked_map

        linked_map.write_linked(
            guest.build, build_flags, control=control, fit=joint_wave_v8.FIT,
            page_count=pages, stream=stream, output_lba=preview or None,
            packet_bytes=stream_head.PACKET, row_sectors=preview_head.ROW_SECTORS,
            rows_bytes=preview_head.ROWS * preview_head.ROW)
    except Exception as error:
        print(f"WARNING: linked memory map export failed: {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
