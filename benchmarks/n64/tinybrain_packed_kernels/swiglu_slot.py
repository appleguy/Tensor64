"""Opt-in exec-down-v1 linker adapter for the make2 V-fold layout.

Use instead of arena_link only on an explicit offer. Also run verify() on
the final sized nm text and keep the driver's normal memory/arena checks.
No code generation, guest edits, runtime choice or latency prediction.
"""
import shlex

SLOT = 0x80028760
SIZE = 0x280
RESERVATION = 32
ARENA = (0x8009e000, 0x8009e400)


def _check(offset):
    if type(offset) is not int or offset not in (0, RESERVATION):
        raise ValueError("expected exec-down-v1 offset 0 or 32")


def link(args, sdk, *, arena, offset):
    _check(offset)
    from bank_link import redirect
    start, end = arena
    if (start, end) != ARENA:
        raise ValueError('unexpected V reservation')
    lead = 0xc0 + offset
    # make2's jv_fetch_down and norm take 0x3e0 together. Use their former
    # joint span for the 0x280-byte callback with complementary padding.
    # norm occupies the old callback slot, jv_fetch_down uses the 0x3c0 gap
    # between .MIPS.abiflags and the fixed V table. Same moves on both arms.
    rows = f"""
    build/native.o(.text.*)
    build/v8_staged_file.o(.text.*)
    build/tinybrain.o(.text.v8_lookup .text.exec_lookup .text.exec_release
        .text.exec_drain .text.exec_project .text.route .text.exec_read
        .text.project_as.constprop.1)
    . = . + {lead:#x};
    build/tinybrain.o(.text.exec_down)
    . = . + {0x3e0-SIZE-lead:#x};
    build/tinybrain.o(.text.fetch_projection .text.project_matrix)
    build/tinybrain.o(.text.norm)
    . = . + 0x80;
    build/tinybrain.o(.text.attention_rows .text.expert .text.expect64
        .text.tensor.* .text.forward.* .text.jva_manifest .text.tb*)
    *(EXCLUDE_FILE (build/tinybrain.o) .text.*)
    """
    extra = ['.sw_fetch 0x8009dc40 : { KEEP(build/tinybrain.o(.text.jv_fetch_down)) }',
             f'.t64_v_fold {start:#x} : {{ KEEP(*(.t64_v_fold)) }}',
             'ASSERT(SIZEOF(.sw_fetch) == 0x1e0, "unexpected fetch section")']
    cmd = list(redirect(args, sdk, extra, before_ctors=True))
    slot = cmd.index('staged')-1
    rule = shlex.quote(' '.join(rows.split()))
    marker = 'awk -v insert='
    if cmd[slot].count(marker) != 1 or cmd[slot].count('{print insert}') != 1:
        raise ValueError('SDK linker stream changed')
    cmd[slot] = cmd[slot].replace(marker, 'awk -v text_rows='+rule+' -v insert=').replace(
        '{print insert}', '{print insert} /^[[:space:]]*[*][(][.]text[.][*][)]/{print text_rows;next}')
    return cmd


def verify(nm, *, offset):
    """Check placement anchors. Return half-open spans in cached addresses."""
    _check(offset)
    start = SLOT + offset
    expected = {
        "exec_down": (start, SIZE),
        "expf": (0x80000800, 0xa0),
        "finitef": (0x80000a70, 0x1c),
        "__ieee754_expf": (0x80000f10, 0x2f0),
        "fetch_projection": (0x80028a80, 0x150),
        "project_matrix": (0x80028be0, 0x714),
        "norm": (0x80029300, 0x1e4),
        "attention_rows": (0x80029580, 0x11c0),
        "forward.part.0": (0x8002c740, 0x167c),
        "jv_fetch_down": (0x8009dc40, 0x1d8),
        "tb_pk_value_parts": (ARENA[0], ARENA[1]-ARENA[0]),
    }
    seen = set()
    for line in nm.splitlines():
        fields = line.split()
        if len(fields) != 4:
            continue
        addr, size, kind, name = fields
        lo, n = int(addr, 16), int(size, 16)
        if name in expected:
            typ = "r" if name == "tb_pk_value_parts" else "t"
            if name in seen or (lo, n) != expected[name] or kind.lower() != typ:
                raise ValueError(f"unexpected exec-down-v1 anchor: {line}")
            seen.add(name)
        elif n and ((lo < SLOT + SIZE + RESERVATION and lo+n > SLOT) or
                    (lo < 0x8009de20 and lo+n > 0x8009dc40)):
            raise ValueError(f"occupied exec-down-v1 slot: {line}")
    if expected.keys() - seen:
        raise ValueError(f"missing exec-down-v1 anchors: {sorted(expected.keys()-seen)}")
    return dict(schema="exec-down-v1", offset=offset, reservation=RESERVATION,
                slot=[SLOT, SLOT+SIZE+RESERVATION], exec_down=[start, start+SIZE],
                hot=[start+0xf0, start+0x170], expf_call=start+0x160,
                finite_expf=[0x80000800, 0x8000085c], fetch=[0x8009dc40, 0x8009de20],
                norm=[0x80029300, 0x800294e4], arena=list(ARENA))
