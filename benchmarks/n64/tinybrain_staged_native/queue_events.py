"""One decode token of the queued reader as events: the build edits, and the decoder.

joint_wave_build.py --events puts queue_events.inc into the guest. The log holds
one token; `python queue_events.py LOG` prints its totals, `--json` every event.

Values of the codes that have any. Spans are in ticks after decoding.
  OP           operator number of tbmt_switch, which the CPU enters
  CARD_APPEND  sectors                PI_APPEND  bytes, and whether it needs a card read
  CARD_DONE    span back to the last look that found this read unfinished
  STEP         span of a queue step that ordinary code ran (it ends here)
  BLOCK        spans back to the first RSP start and to the last halt seen, then
               the block's sums: RSP busy, CPU waiting for RSP, for SP DMA, folding
A wrong guess leaves the log: decode() removes the reads that were taken back
before they started. One that did run becomes DROPPED with its number k; it has no
TAKE or GIVE.
The k-th CARD_* and PI_* event of a kind belongs to the k-th read of the token.
TAKE and GIVE are the first and last use of the next PI block in queue order;
RESIDENT is a block that never leaves RDRAM. A PI block's landing alternates.
"""
import argparse
import json
from pathlib import Path
import re

from mixed_direct_build import edit

HERE = Path(__file__).resolve().parent
CODES = re.search(r"enum \{ VR_PAD,(.*?)VR_CODES", (HERE / "queue_events.inc").read_text(), re.S)
CODES = ["PAD"] + re.findall(r"VR_(\w+)", CODES.group(1))
VALUES = {"OP": 1, "CARD_APPEND": 1, "PI_APPEND": 1, "CARD_DONE": 1, "STEP": 1, "CUT": 1, "DEAD": 1, "BLOCK": 6, "JOB": 5}

KERNELS = """
extern unsigned vr_on;
unsigned vr_block(uint16_t *);
static struct { uint32_t first,start,halt,sum[4]; bool any; } ev;
static uint32_t pk_count(void);
static void ev_start(void)
{
    ev.start=pk_count();
    if (!ev.any) ev.first=ev.start;
    ev.any=true;
}
static void ev_wait(unsigned target,uint32_t since)
{
    uint32_t t=pk_count();
    if (target&SP_STATUS_BROKE) { ev.sum[0]+=t-ev.start; ev.halt=t; }
    ev.sum[target && target!=SP_STATUS_HALTED ? 1 : 2]+=t-since;
}
#define EV_FOLD(call) do { uint32_t since=pk_count(); call; ev.sum[3]+=pk_count()-since; } while (0)
/* The spans of the block since the last call, and none after it. */
unsigned vr_block(uint16_t *v)
{
    uint32_t t=pk_count(),span[6]={t-ev.first,t-ev.halt,ev.sum[0],ev.sum[1],ev.sum[2],ev.sum[3]};
    unsigned any=ev.any;
    for (unsigned i=0;i<6;i++) v[i]=span[i]>>2>0xffffu ? 0xffffu : span[i]>>2;
    memset(&ev,0,sizeof ev);
    return any;
}
"""


def native(data):
    data = edit(data, "void tbmt_switch(unsigned op)\n{\n",
                (HERE / "queue_events.inc").read_text() +
                "\nvoid tbmt_switch(unsigned op)\n{\n    if (vr_on) vr_one(VR_OP,op);\n")
    data = edit(data, "    phase_index=i;\n    owner=0;\n", "    phase_index=i;\n    owner=0;\n    vr_mark(i);\n")
    return edit(data, "        vs_report(end-1);\n", "        vs_report(end-1);\n        vr_report();\n")


def kernels(data):
    data, n = re.subn(r"\n( +)((?:reduce\(input, previous_slab|fold_q8\(|fold_strip\(|q4s_fold\()[^;]*\));", r"\n\1EV_FOLD(\2);", data)
    if n != 7:
        raise ValueError(f"{n} folds")
    data, n = re.subn(r"( +)(Q6D_FOLD\(q6d_fold\([^;]*\)\));", r"\1EV_FOLD(\2);", data)
    if n != 3:
        raise ValueError(f"{n} down folds")
    launch = "*SP_STATUS = SP_WSTATUS_CLEAR_HALT"
    if data.count(launch) != 3:
        raise ValueError("the RSP starts moved")
    data = data.replace(launch, "ev_start();\n    " + launch)
    data = edit(data, "static bool wait_sp(unsigned mask, unsigned target)\n",
                KERNELS + "\nstatic bool wait_sp(unsigned mask, unsigned target)\n")
    return edit(data, "            return false;\n    }\n    return true;\n}\n\nstatic bool transfer(",
                "            return false;\n    }\n    ev_wait(target, start);\n    return true;\n}\n\nstatic bool transfer(")


def core(data):
    """Name the attention arithmetic, which runs on the CPU inside one operator."""
    codes = f"extern void vr_event(unsigned);\nenum {{ EV_ATTEND={CODES.index('ATTEND')}, EV_KV={CODES.index('KV')}, EV_CODE={CODES.index('CODE')} }};\n"
    data = edit(data, "        attend(layer, i);\n", "        vr_event(EV_ATTEND);\n        attend(layer, i);\n        vr_event(EV_CODE);\n")
    # Eight positions of bytes, or one of halfwords, start a row of packed or FP16 keys.
    room = ("(uint16_t *)kv_rows[LAYERS-1-part/4].key[part%4][5]" if "kv_rows[LAYERS]" in data
            else "TB_HISTORY_ROW(keys,LAYERS-1-part/4,part%4,40)")
    codes += f"uint16_t *vr_room(unsigned part) {{ return {room}; }}\n"
    return edit(data, "static int attention_rows(", codes + "static int attention_rows(")


def apply(unit, data):
    part = {"native.c": native, "packed_kernels.c": kernels, "tinybrain.c": core}.get(unit.name)
    return part(data) if part else data


def settle(events):
    """Remove the reads that a cut took back; name those that ran for nothing."""
    out, cards, packets, before = [], [], [], []
    for event in events:
        t, name, v = event
        if name == "CARD_APPEND":
            cards.append(event)
        elif name == "PI_APPEND":
            packets.append(event)
        elif name == "CUT":
            gone = [cards.pop() for _ in range(v[0] >> 8)] + [packets.pop() for _ in range(v[0] & 255)]
            out = [e for e in out if not any(e is g for g in gone)]
            before = list(packets)
            continue
        elif name == "DEAD":
            dead = before[len(before) - (v[0] & 0x7fff)]
            if v[0] >> 15:
                packets = [e for e in packets if e is not dead]
                out = [e for e in out if e is not dead]
                continue
            event = (t, "DROPPED", dead)
        out.append(event)
    return [(t, n, [next(k for k, e in enumerate(packets) if e is v)]) if n == "DROPPED" else (t, n, v)
            for t, n, v in out]


def decode(text):
    """The header, and the events as (ticks from the token's start, name, values)."""
    head = re.search(r"TBDS,EVENTS,(\S+)", text)
    if not head:
        raise ValueError("no event log")
    head = {k: int(v) for k, v in (f.split("=") for f in head.group(1).split(","))}
    words = []
    for at, row in re.findall(r"TBDS,EV,at=(\d+),([0-9a-f]+)", text):
        if int(at) != len(words) or len(row) % 4:
            raise ValueError(f"event row {at} is missing or cut")
        words += [int(row[i:i + 4], 16) for i in range(0, len(row), 4)]
    if len(words) != head["words"]:
        raise ValueError(f"{len(words)} of {head['words']} event words")
    out, t, i, unit = [], 0, 0, head["unit"]
    while i < len(words):
        name, d = CODES[words[i] >> 11], words[i] & 0x7ff
        i += 1
        if d == 0x7ff:
            d = words[i]
            i += 1
        t += d
        n = VALUES.get(name, 0)
        v = words[i:i + n]
        i += n
        if name in ("CARD_DONE", "STEP", "BLOCK"):
            v = [x * unit for x in v]
        elif name == "PI_APPEND":
            v = [(v[0] & 0x7fff) * 16, v[0] >> 15]
        if name != "PAD":
            out.append((t * unit, name, v))
    return head, settle(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    head, events = decode(a.log.read_text(errors="replace"))
    if a.json:
        print(json.dumps({"head": head, "events": events}))
        return
    count = {}
    for _, name, _ in events:
        count[name] = count.get(name, 0) + 1
    ms = head["hz"] / 1000
    print(head, f"token {events[-1][0] / ms:.1f} ms")
    print(count)
    names = ("RSP busy", "CPU waits for RSP", "CPU waits for SP DMA", "CPU folds")
    for k, name in enumerate(names):
        print(f"{name}: {sum(v[2 + k] for _, n, v in events if n == 'BLOCK') / ms:.1f} ms")


if __name__ == "__main__":
    main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
