"""The output layer in two steps: a small preview table in RDRAM, then the best 1,536 rows by two bits a
weight and the best 64 of those as shipped.

joint_wave_build.py --preview LBA reads the output layer from the card file at LBA, made by

    preview_head.py Q4_K_M.gguf STATES OUT.bin

STATES is a directory of state-*.f32: inputs of the output layer (n x 768 floats) that the
same model gave on sample prompts. They say which directions matter; no weight changes, and
the final scores use the shipped codes only.

The preview is W ~ T P + bias: P takes a state to 256 numbers, T holds 32,000 x 256 two-bit
codes. The fit minimises the error of the scores over the states (a low-rank shortlist as in
SVD-softmax, Shim et al., NeurIPS 2017, weighted by the states' covariance); a few rounds
then refit P to the rounded codes and the codes to P.

File: ROW_SECTORS sectors with the rows, 630 bytes each, in the place of the packed Q6 rows on
the card and in cartridge memory; then the preview (`Preview` below), which stays in RDRAM.
A row factor is stored as 2^27 times its value, which is exact for all of them.
Byte formats: pack_scan, pack_rotation, pack_rows.
"""
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "tinybrain_packed_kernels"
ROWS, COLUMNS, KEEP = 32000, 256, 1536
LAST = 64      # rows of the third step
CLOCK = False  # time the parts of the output layer
FAST = False   # the second and third steps from preview_rows.inc
ROW, ROW_SECTORS = 630, 39385
BLOCK = 5 * COLUMNS + 48
SCAN = ROWS // 16 * BLOCK
ROTATION = COLUMNS * 768 // 2
TABLES = 4 * (COLUMNS + 3 * COLUMNS + 4)
PREVIEW = SCAN + ROTATION + TABLES
SECTORS = ROW_SECTORS + -(-PREVIEW // 512)
RH_LBA = 15668224 + 468224 + 1505       # checked against the guest's own value in native()
CODE_PEAK = 80                          # 16 codes of a group then stay within the kernel's limit


def split(blocks):
    """GGUF Q6_K blocks (rows * 3, 210) -> low four bits, top two bits (rows, 768), scale bytes (rows, 48), factors (rows, 3)."""
    low, top = blocks[:, :128].reshape(-1, 2, 64), blocks[:, 128:192].reshape(-1, 2, 32)
    half = np.frombuffer(blocks[:, 208:].tobytes(), "<f2").astype(np.float64) * 2**27
    m = half.astype(np.int64)
    if (m != half).any() or np.abs(m).max() > 32767:
        raise ValueError("a row factor is not exact in 16 bits")
    return (np.concatenate([low & 15, low >> 4], 2).reshape(-1, 768),
            np.concatenate([top >> s & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 768),
            blocks[:, 192:208].reshape(-1, 48), m.reshape(-1, 3))


def pack_rows(low, top, scale, m):
    """A group is 16 weights. 384 bytes of low bits: byte 8g+k = weight k | weight 8+k << 4.
    192 bytes of top bits: byte 8p+k = group 2p weight k | group 2p+1 weight k << 2 |
    group 2p weight 8+k << 4 | group 2p+1 weight 8+k << 6. 48 scales. 3 factors."""
    n = len(low)
    low, top = low.astype(np.uint8).reshape(n, 48, 2, 8), top.astype(np.uint8).reshape(n, 24, 2, 2, 8)
    return np.concatenate([
        (low[:, :, 0] | low[:, :, 1] << 4).reshape(n, 384),
        (top[:, :, 0, 0] | top[:, :, 1, 0] << 2 | top[:, :, 0, 1] << 4 | top[:, :, 1, 1] << 6).reshape(n, 192),
        scale.astype(np.uint8),
        np.frombuffer((m & 0xffff).astype(">u2").tobytes(), np.uint8).reshape(n, 6)], 1)


def pack_scan(code, scale, m, bias):
    """code (n, 16, 256) of 0-3, scale (n, 16, 16), m, bias (n, 16) -> (n, 1328) bytes.

    Two tiles of 128 columns: 512 bytes of codes, 16 of row factors, 128 of scales. Four
    columns of 16 rows are 16 bytes, shifted by half a byte: rows 8-15 fill the high halves
    of bytes 0-15 and rows 0-7 the low halves of bytes 1-16. Rows 8-15 have odd columns
    less 2, as two's complement. The last low half shares its byte with the eighth row
    factor, whose low four bits must be 0. Then a signed bias byte a row."""
    n = len(code)
    if (m[:, 7::8] & 15).any():
        raise ValueError("the eighth row factor of a tile has low bits")
    top = code.astype(np.uint8).copy()
    top[:, 8:, 1::2] ^= 2
    out = np.zeros((n, BLOCK), np.uint8)
    for t in range(2):
        w = top[:, :, 128 * t:128 * t + 128].reshape(n, 16, 32, 4)
        pair = w[..., 0::2] | w[..., 1::2] << 2
        line, at = np.zeros((n, 513), np.uint8), 16 * np.arange(32)
        for i in range(8):
            line[:, at + 2 * i] |= pair[:, 8 + i, :, 0] << 4
            line[:, at + 2 * i + 1] |= pair[:, i, :, 0] | pair[:, 8 + i, :, 1] << 4
            line[:, at + 2 * i + 2] |= pair[:, i, :, 1]
        factor, tile = m[:, 8 * t:8 * t + 8] & 0xffff, out[:, 656 * t:656 * t + 656]
        tile[:, :513] = line
        tile[:, 512] |= (factor[:, 7] & 0xf0).astype(np.uint8)
        tile[:, 513:528:2] = factor >> 8
        tile[:, 514:528:2] = factor[:, :7] & 255
        tile[:, 528:] = (scale[:, :, 8 * t:8 * t + 8].transpose(0, 2, 1).reshape(n, 128) & 255).astype(np.uint8)
    out[:, 1312:] = (bias & 255).astype(np.uint8)
    return out


def pack_rotation(code):
    """code (outputs, 768) of -8..7 -> (outputs / 8, 3, 1024): byte 8p+k = input 2p | input 2p+1 << 4 of output k."""
    n = (code + 8).astype(np.uint8).reshape(-1, 8, 3, 128, 2)
    return (n[..., 0] | n[..., 1] << 4).transpose(0, 2, 3, 1).reshape(-1, 3, 1024)


def two_bits(table):
    """Rows of floats as (code - 1.53125) x scale (-127..127) x factor, one scale a 16 columns: code, scale, factor."""
    n, k = table.shape
    t = table.reshape(n, k // 16, 16)
    peak, best = np.abs(t).max(2, keepdims=True) + 1e-9, None
    for sign in (1, -1):
        for c in (.45, .55, .65, .75, .9):
            s = sign * peak * c
            for _ in range(2):
                q = np.clip(np.round(t / s + 1.53125), 0, 3)
                v = q - 1.53125
                s = (v * t).sum(2, keepdims=True) / (v * v).sum(2, keepdims=True)
                s[np.abs(s) < 1e-9] = 1e-9
            e = ((v * s - t)**2).sum(2, keepdims=True)
            best = (q, s, e) if best is None else tuple(np.where(e < best[2], x, y) for x, y in zip((q, s, e), best))
    q, s, _ = best
    factor = np.abs(s[..., 0]).max(1) / 127
    return q.reshape(n, k).astype(np.uint8), np.round(s[..., 0] / factor[:, None]).astype(np.int64), factor


def rescale(code, want, metric, scale):
    """The best scale of each group of 16 columns for these codes, the other groups held."""
    q = code - 1.53125
    for _ in range(2):
        for a in range(q.shape[1] // 16):
            i = slice(16 * a, 16 * a + 16)
            table = q * np.repeat(scale, 16, 1)
            part = q[:, i] @ metric[i, i]
            rest = want[:, i] - table @ metric[:, i] + table[:, i] @ metric[i, i]
            scale[:, a] = (rest * q[:, i]).sum(1) / (part * q[:, i]).sum(1)
    return scale


def refit(target, basis, code, scale, rounds):
    """target ~ table @ basis.T with the table's codes and scales: basis and table in turn, each best for the other."""
    code, scale = code.astype(np.float32), scale.astype(np.float32)
    for _ in range(rounds):
        table = (code - 1.53125) * np.repeat(scale, 16, 1)
        basis = np.linalg.solve(table.T.astype(np.float64) @ table, table.T @ target).T.astype(np.float32)
        metric, want = basis.T @ basis, target @ basis
        scale = rescale(code, want, metric, scale)
        each = np.repeat(scale, 16, 1)
        table = (code - 1.53125) * each
        for j in range(table.shape[1]):
            best = table[:, j] + (want[:, j] - table @ metric[:, j]) / metric[j, j]
            code[:, j] = np.clip(np.round(best / each[:, j] + 1.53125), 0, 3)
            table[:, j] = (code[:, j] - 1.53125) * each[:, j]
        scale = rescale(code, want, metric, scale)
    return basis, code.astype(np.uint8), scale


def fit(weights, states, reg=.03, balance=.5, offset=0.0, rounds=3):
    """The preview of `weights` (rows, 768) for inputs like `states`, as integers and scales. `offset` is added to each row's scores."""
    mean = states.mean(0)
    z = (states - mean).astype(np.float64)
    c = z.T @ z / len(z)
    c += reg * np.trace(c) / 768 * np.eye(768)
    e, q = np.linalg.eigh(c)
    root, inverse = q * np.sqrt(e) @ q.T, q / np.sqrt(e) @ q.T
    target = (weights @ root).astype(np.float32)
    _, v = np.linalg.eigh(target.T.astype(np.float64) @ target)
    v = v[:, ::-1][:, :COLUMNS]
    table = target @ v
    size = np.sqrt((table**2).mean(0))**(balance - 1)
    code, scale, factor = two_bits((table * size).astype(np.float32))
    basis, code, scale = refit(target, v / size, code, scale * factor[:, None], rounds)
    factor = np.abs(scale).max(1) / 127
    scale = np.round(scale / factor[:, None]).astype(np.int64)
    unit = factor.max() / 32767
    m = np.round(factor / unit).astype(np.int64)
    m[7::8] = np.minimum(m[7::8] + 8 & ~15, 32752)
    turn = (inverse @ basis).T.reshape(COLUMNS, 3, 256)
    best = None
    for part in (.6, .7, .8, .9, 1):
        s = np.abs(turn).max(2, keepdims=True) * part / 7
        r = np.clip(np.round(turn / s), -8, 7)
        e = ((r * s - turn)**2).sum(2, keepdims=True)
        best = (r, s, e) if best is None else tuple(np.where(e < best[2], x, y) for x, y in zip((r, s, e), best))
    turn, turn_scale = best[0].astype(np.int64).reshape(COLUMNS, 768), best[1][..., 0]
    middle = (turn.reshape(COLUMNS, 3, 256) * turn_scale[..., None]).reshape(COLUMNS, 768) @ mean
    bias = weights @ mean + offset
    bias_unit = np.abs(bias).max() / 127
    # One step of a 16-bit score. The scores of the sample inputs reach 3/4 of the range,
    # and the kernel's factors (guest: al = gain x input step, beta) stay below 32768.
    y = np.stack([rotate(turn, turn_scale, middle, *prepare(x)) for x in states])
    step = np.abs(y).max(1) / CODE_PEAK
    peak = float((states @ weights.T).max())
    gain = min(24576 / peak * 128 * 32768 * 2048 * unit, 30000 / step.max())
    beta = 8 * bias_unit * gain / (128 * 32768 * 2048 * unit)
    if beta > 32767:
        raise ValueError("bias")
    return dict(code=code, scale=scale, m=m, bias=np.round(bias / bias_unit).astype(np.int64),
                turn=turn, turn_scale=turn_scale, middle=middle, gain=gain, beta=round(beta))


def prepare(x):
    """The guest's 8-bit input codes and their scales, one a 256 columns."""
    peak = np.abs(x.reshape(3, 256)).max(1) / 127
    return np.round(x.reshape(3, 256) / peak[:, None]).astype(np.int64), peak


def rotate(turn, turn_scale, middle, q, alpha):
    return (np.einsum("ksc,sc->ks", turn.reshape(-1, 3, 256), q) * turn_scale * alpha).sum(1) - middle


def fit_twice(weights, states, reg=.03):
    """fit(), then again with each row's mean error over `states` added to its scores."""
    p, true = fit(weights, states, reg), states @ weights.T
    part, code, some = [], (p["code"] - 1.53125) * np.repeat(p["scale"], 16, 1) * p["m"][:, None], slice(0, None, 13)
    for x in states:
        y = rotate(p["turn"], p["turn_scale"], p["middle"], *prepare(x))
        unit = np.abs(y).max() / CODE_PEAK
        part.append(np.round(y / unit) * round(p["gain"] * unit))
    score = (np.array(part, np.float32) @ code.astype(np.float32).T) * 2.0**-30 + (p["bias"] * p["beta"]).astype(np.float32)
    u, v = score[:, some].astype(np.float64), true[:, some].astype(np.float64)
    a = ((u - u.mean()) * (v - v.mean())).mean() / u.var()
    mean = true.mean(0, dtype=np.float64) - v.mean() - a * (score.mean(0, dtype=np.float64) - u.mean())
    return fit(weights, states, reg, offset=mean)


def pack_preview(p):
    f = lambda x: np.asarray(x, ">f4").tobytes()
    data = (pack_scan(p["code"].reshape(-1, 16, COLUMNS), p["scale"].reshape(-1, 16, COLUMNS // 16), p["m"].reshape(-1, 16),
                      p["bias"].reshape(-1, 16)).tobytes() + pack_rotation(p["turn"]).tobytes()
            + f(p["middle"]) + f(p["turn_scale"]) + f([p["gain"], p["beta"], 0, 0]))
    if len(data) != PREVIEW:
        raise ValueError("preview size")
    return data


def write(gguf, states, out):
    from gguf import GGUFReader
    from gguf.quants import dequantize
    table = {t.name: t for t in GGUFReader(gguf).tensors}["token_embd.weight"]
    weights = dequantize(table.data, table.tensor_type).astype(np.float32).reshape(ROWS, 768)
    rows = pack_rows(*split(np.array(table.data, np.uint8).reshape(-1, 210))).tobytes()
    if len(rows) != ROWS * ROW or len(rows) + 2 > ROW_SECTORS * 512:
        raise ValueError("unexpected table")
    x = np.concatenate([np.fromfile(f, np.float32).reshape(-1, 768) for d in states.split(",") for f in sorted(Path(d).glob("state-*.f32"))])
    data = rows.ljust(ROW_SECTORS * 512, b"\0") + pack_preview(fit_twice(weights, x))
    Path(out).write_bytes(data.ljust(SECTORS * 512, b"\0"))


FETCH = """
/* The preview of the output layer, for as long as the program runs. */
uint8_t pv_store[%(store)du] __attribute__((aligned(64),section(".bss.vs_more")));

/* First token only: card to RDRAM by way of the two scratch pages. */
void pv_fetch(void)
{
    static const uint32_t page[2]={VS_LOW,VS_HIGH};
    uint32_t used[2]={0,0};
    vs_start();
%(first)s    for (uint32_t at=0,i=0;at<sizeof pv_store;i^=1) {
        uint32_t n=sizeof pv_store-at;
        if (n>VS_PAGE) n=VS_PAGE;
        while (vq.pi_put-vq.released>=8u) {
            vq_wait(vq.released);
            vq_release();
        }
        vs.from[VQ_AT(vq.pi_put)]=vs.ring;
        if (!vq_sd(%(lba)du+at/512u,n/512u,page[i],used[i]) ||
            !vq_pi(pv_store+at,page[i],n,vq.sd_put,0)) v8c_retain(&controller,232);
        used[i]=vq.pi_put;
        vq_poll();
        at+=n;
    }
    while (vq.released!=vq.pi_put) {
        vq_wait(vq.released);
        vq_release();
    }
    vs.tail=vq.pi_put;                  /* vs_pi() would find these packets' places overwritten */
    vs_stop();
}

/* Polled PI reads of single rows, before or after the queue's token. */
void hp_rows_open(void *ram,unsigned bytes)
{
    struct v8_image_c *c=&controller;
    if (vs.token || !v8c_landing(ram,bytes) || v8c_tuple()!=V8C_BOOT) v8c_retain(c,231);
    data_cache_hit_writeback_invalidate(ram,bytes);
    v8c_idle(c);
    v8c_tune(V8C_PWD0);
}
void hp_pull(void *ram,unsigned token)
{
    v8c_idle(&controller);
    dma_read_raw_async(ram,RH_CART+token*%(row)du,%(row)du+2u);
}
void hp_pull_short(void *ram,unsigned token)
{
    v8c_idle(&controller);
    dma_read_raw_async(ram,RH_CART+token*%(row)du+384u,%(row)du-384u+2u);
}
void hp_rows_wait(void) { v8c_idle(&controller); }
void hp_rows_close(void)
{
    v8c_idle(&controller);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_tune(V8C_BOOT);
}
"""


def native(data, lba, skip=0, store=SECTORS - ROW_SECTORS, before="", after=""):
    """The card file: rows, `skip` sectors that `before` reads, then `store` sectors for RDRAM."""
    from mixed_direct_build import edit
    # libdragon keeps 64 KB for the stack; 2.5 KB is the most seen in use. The display needs the heap.
    data = edit(data, "int main(void)\n{\n    struct jl_session life={0};\n",
                "int main(void)\n{\n    struct jl_session life={0};\n    __heap_top+=32768;\n")
    data = edit(data, "static uint32_t vf_card(struct v8_image_c *c,uint32_t lba,uint32_t sectors)\n{\n",
                "static uint32_t vf_card(struct v8_image_c *c,uint32_t lba,uint32_t sectors)\n{\n"
                f"    if (lba-{RH_LBA}u<{ROW_SECTORS}u) return lba-{RH_LBA}u+{lba}u;\n")
    # Only the first token reads the card here; the queue checks nothing else by this name.
    first, count = lba + ROW_SECTORS, skip + store
    more = f"(((n) && (n)<=256u && (lba)>={first}u && (lba)-{first}u<={count}u-(n)) || "
    data, found = re.subn(r"(#define VQ_ADMITTED\(lba,n\) )(\(.*\))\n", lambda m: m[1] + more + m[2] + ")\n", data)
    if found != 1:
        raise ValueError("the queue's card range moved")
    data = edit(data, "RQ_BANDS/MRP_LAYERS : HP_COUNT;", "RQ_BANDS/MRP_LAYERS : 0;")
    data = edit(data, "vs.dense!=RQ_BANDS+HP_COUNT ||\n        rq.visited!=RQ_BANDS || rh.visited!=HP_COUNT)",
                "vs.dense!=RQ_BANDS || rq.visited!=RQ_BANDS || rh.visited)")
    data = edit(data, "if (jv.kind || rh.visited!=HP_COUNT) v8c_retain(&controller,232); }",
                "if (jv.kind || rh.visited) v8c_retain(&controller,232); }")
    data = edit(data, "rh.visited!=(i==1 ? 0u : 308u)", "rh.visited!=(i==2 ? 308u : 0u)")
    data = edit(data, "\nstatic void vs_close(void)\n", f"\n_Static_assert(RH_LBA=={RH_LBA} && RH_N=={ROW_SECTORS}, \"output layer\");"
                + FETCH % dict(store=store * 512, lba=first + skip, row=ROW, first=before) + after + "\nstatic void vs_close(void)\n")
    data = edit(data, '    debugf(TAG ",MEDIA,build=" BUILD ',
                """    {
        extern unsigned short tb_top_rank[128];
        extern unsigned tb_top_tokens,tb_top_offers;
        char line[600];
        unsigned used=0;
        for (unsigned i=0;i<tb_top_tokens && i<128u;++i)
            used+=(unsigned)snprintf(line+used,sizeof line-used,"%u.",(unsigned)tb_top_rank[i]);
        debugf("TBDS,TOP,tokens=%u,offers=%u,ranks=%s\\n",tb_top_tokens,tb_top_offers,line);
    }
    debugf(TAG ",MEDIA,build=" BUILD """)
    if FAST:
        data = edit(data, "void hp_rows_wait(void) {", "uint32_t hp_rows_base(void) { return RH_CART; }\nvoid hp_rows_wait(void) {")
    if CLOCK:
        data = edit(data, '        debugf("TBDS,TOP,tokens=', '''        extern unsigned tb_pv_clock[12];
        for (unsigned i=0;i<12u;++i) debugf("TBDS,HEADCLOCK,i=%u,ticks=%u\\n",i,tb_pv_clock[i]);
        debugf("TBDS,TOP,tokens=''')
    return data


def clock(data):
    """Ticks (46.875 MHz) by part: 0 input, 1 scan, 2 short rows, 3 their order, 4 full rows,
    5 the choice; inside the short rows 6 waits for the bus, 7 for the RSP, 8 the RSP's
    starts; 11 tokens."""
    from mixed_direct_build import edit
    for old, new in (
            ("static bool pv_scan(void)\n{\n", "unsigned tb_pv_clock[12];\n"
             "#define PV_NOW() ({ unsigned t_; asm volatile(\"mfc0 %0,$9\\n nop\":\"=r\"(t_)); t_; })\n"
             "#define PV_ADD(i,since) (tb_pv_clock[i]+=PV_NOW()-(since))\nstatic bool pv_scan(void)\n{\n"),
            *((("    while (pi[4]&3u) {}\n", "    const unsigned t0=PV_NOW();\n    while (pi[4]&3u) {}\n    PV_ADD(6,t0);\n"),
               ("        if (c<chunks) hp_rows_wait();\n        if (c && c<=chunks && !tb_pv_wait(&packed_sp,pv->sum[(c-1)&1],sizeof pv->sum[0])) return false;\n",
                "        const unsigned t1=PV_NOW();\n        if (c<chunks) hp_rows_wait();\n        PV_ADD(8,t1);\n        const unsigned t2=PV_NOW();\n"
                "        if (c && c<=chunks && !tb_pv_wait(&packed_sp,pv->sum[(c-1)&1],sizeof pv->sum[0])) return false;\n        PV_ADD(7,t2);\n"),
              ) if FAST else (
            ("        if (c && c<=chunks &&\n", "        const unsigned t0=PV_NOW();\n        if (c && c<=chunks &&\n"),
            ("pv->sum[(c-1)&1],PV_CHUNK)) return false;\n", "pv->sum[(c-1)&1],PV_CHUNK)) return false;\n        if (brief) PV_ADD(8,t0);\n"),
            ("        if (c<chunks) hp_rows_wait();\n", "        const unsigned t1=PV_NOW();\n        if (c<chunks) hp_rows_wait();\n"
             "        const unsigned t2=PV_NOW();\n        if (brief) tb_pv_clock[6]+=t2-t1;\n"),
            ("sizeof pv->sum[0])) return false;\n", "sizeof pv->sum[0])) return false;\n        if (brief) PV_ADD(7,t2);\n"))),
            ("    hp_rows_open(pv->row,sizeof pv->row);\n", "    unsigned t=PV_NOW();\n    hp_rows_open(pv->row,sizeof pv->row);\n"),
            (("    for (unsigned i=0;i<PV_LAST;++i) pv->last[i]=", "    PV_ADD(2,t); t=PV_NOW();\n    for (unsigned i=0;i<PV_LAST;++i) pv->last[i]=") if FAST else
             ("    for (unsigned i=0;i<PV_KEEP;++i) {          /* integers", "    PV_ADD(2,t); t=PV_NOW();\n    for (unsigned i=0;i<PV_KEEP;++i) {          /* integers")),
            ("    if (!pv_exact(pv->last,PV_LAST,false)) return -1;\n    hp_rows_close();\n",
             "    PV_ADD(3,t); t=PV_NOW();\n    if (!pv_exact(pv->last,PV_LAST,false)) return -1;\n    hp_rows_close();\n    PV_ADD(4,t); t=PV_NOW();\n"),
            ("    ++tb_top_tokens;\n    return (int)", "    ++tb_top_tokens;\n    PV_ADD(5,t);\n    ++tb_pv_clock[11];\n    return (int)"),
            ("    if (!pv_turn(q,&al,&beta) || !tb_pv_scan_begin(&packed_sp,q,al,beta) || !pv_scan()) goto fault;\n",
             "    unsigned t=PV_NOW();\n    if (!pv_turn(q,&al,&beta) || !tb_pv_scan_begin(&packed_sp,q,al,beta)) goto fault;\n    PV_ADD(0,t);\n    t=PV_NOW();\n"
             "    if (!pv_scan()) goto fault;\n    PV_ADD(1,t);\n")):
        data = edit(data, old, new)
    return data


def code():
    if KEEP % 32 or LAST % 32 or not 0 < LAST <= KEEP <= 2560:
        raise ValueError("list lengths are multiples of 32, the first at most 2,560")
    data = (HERE / "preview_head.inc").read_text()
    was = "PV_KEEP=1536, PV_LAST=64,"
    if data.count(was) != 1:
        raise ValueError("list lengths in preview_head.inc")
    data = data.replace(was, f"PV_KEEP={KEEP}, PV_LAST={LAST},")
    if FAST:
        begin, end = "/* pv->got: scores of n rows", "    for (unsigned i=0;i<PV_LAST;++i) pv->last[i]=pv->top[i].key;\n"
        if data.count(begin) != 1 or data.count(end) != 1:
            raise ValueError("the row steps moved")
        data = data[:data.index(begin)] + (HERE / "preview_rows.inc").read_text() + data[data.index(end):]
    return clock(data) if CLOCK else data


def core(data):
    begin, end = "extern bool hp_open(void);\nextern const void *hp_read(unsigned);\n", '    return fail("packed output head");\n}\n'
    if data.count(begin) != 1 or data.count(end) != 1 or data.index(begin) > data.index(end):
        raise ValueError("the output layer moved")
    return data[:data.index(begin)] + code() + data[data.index(end) + len(end):]


def apply(unit, data, lba, stream=None):
    if unit.name == "native.c":
        if stream:
            import stream_head
            skip = stream[0] * 16 * BLOCK // 512
            return native(data, lba, skip, SECTORS - ROW_SECTORS - skip, stream_head.fetch(stream, lba))
        return native(data, lba)
    if unit.name == "tinybrain.c":
        return core(data)
    if unit.name == "packed_kernels.c":
        return data + "\n" + (KERNEL / "preview_words.inc").read_text() + (KERNEL / "preview.c").read_text()
    return data


if __name__ == "__main__":
    write(*sys.argv[1:])

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
