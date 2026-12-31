"""--opening FILE: the chat format's first tokens are the same in every prompt, and their attention history depends on
nothing after them. FILE holds that history, so the first token computes the rest of the prompt only.

The table travels as the first contents of the scratch buffer, which nothing uses before the decoder's setup, so it
takes no RDRAM of its own. A prompt that starts otherwise is computed whole.
--say-opening prints the table after a run without it; `python3 fixed_opening.py LOG FILE` writes FILE from that log."""
import json
import re
import sys

from mixed_direct_build import edit

LAYERS, ROW = 12, 4 * 64 * 2 + 4 * 2 * 4    # key and value codes of four heads, two scales each

LOOP = """
/* The first positions of all layers: key codes, value codes, scales. */
enum { OPENING=%d, OPENING_BYTES=OPENING*%d*LAYERS };
static uint8_t *opening_walk(uint8_t *at, void (*move)(uint8_t *, uint8_t *, unsigned))
{
    for (int l=0;l<LAYERS;l++) for (unsigned p=0;p<OPENING;p++) for (unsigned k=0;k<4;k++) {
        for (unsigned i=0;i<64;i++) move(at++,(uint8_t *)&kv_rows[l].key[k][0][i][p],1);
        for (unsigned i=0;i<8;i++,at+=8) move(at,(uint8_t *)kv_rows[l].value[k][i][p],8);
        move(at,(uint8_t *)&kv_rows[l].ks[k][p],4); at+=4;
        move(at,(uint8_t *)&kv_rows[l].vs[k][p],4); at+=4;
    }
    return at;
}
"""

SAY = """
static void opening_out(uint8_t *at, uint8_t *row, unsigned n) { memcpy(at,row,n); }
void tb_say_opening(void)
{
    opening_walk(buffer,opening_out);
    for (unsigned i=0;i<OPENING_BYTES;i+=32) {
        char text[65];
        for (unsigned j=0;j<32;j++) snprintf(text+2*j,3,"%%02x",buffer[i+j]);
        fprintf(stderr,"TBDS,OPENING,i=%%u,%%s\\n",i,text);
    }
}
"""

LOAD = """
unsigned tb_opening;            /* positions of this prompt that were there */
static bool opening_there;
static void opening_in(uint8_t *at, uint8_t *row, unsigned n) { memcpy(row,at,n); }
/* Before anything else uses the scratch buffer. */
void tb_opening_load(void)
{
    if (opening_there) return;
    opening_walk(buffer,opening_in);
    for (int l=0;l<LAYERS;l++) {
        for (unsigned k=0;k<4;k++) {
            data_cache_hit_writeback(kv_rows[l].key[k][0],512);
            for (unsigned i=0;i<8;i++) data_cache_hit_writeback(kv_rows[l].value[k][i],(OPENING*8+15)&~15u);
        }
        kv_rows[l].live=OPENING;
    }
    opening_there=true;
}
int tb_prompt_step(const int *tokens, int count)
{
    static const int opening[OPENING]={%s};
    tb_opening=0;
    if (opening_there && !position && count>OPENING && !memcmp(tokens,opening,sizeof opening)) {
        for (int l=0;l<LAYERS;l++) kv_rows[l].live=OPENING;
        position=tb_opening=OPENING;
    }
    return forward(tokens+tb_opening,count-(int)tb_opening,1);
}
"""

STEP = "int tb_prompt_step(const int *tokens, int count) { return forward(tokens, count, 1); }\n"
PROTO = "extern void data_cache_hit_writeback(volatile const void *, unsigned long);\n"


def say(unit, data, count=3):
    if unit.name == "tinybrain.c":
        return edit(data, STEP, STEP + LOOP % (count, ROW) + SAY.replace("%%", "%"))
    if unit.name == "native.c":
        data = edit(data, "\nint main(void)\n{\n", "\nextern void tb_say_opening(void);\nint main(void)\n{\n")
        return edit(data, "    if (bad) debugf(TAG \",FAIL,reason=", "    if (!bad) tb_say_opening();\n    if (bad) debugf(TAG \",FAIL,reason=")
    return data


def apply(unit, data, table):
    ids, rows = table["ids"], bytes.fromhex(table["rows"])
    if len(rows) != len(ids) * ROW * LAYERS:
        raise ValueError("the opening's table has another size")
    if unit.name == "tinybrain.c":
        data = edit(data, "static uint8_t buffer[BAND + SECTOR] __attribute__((aligned(64)));",
                    "static uint8_t buffer[BAND + SECTOR] __attribute__((aligned(64)))={" + ",".join(map(str, rows)) + "};")
        return edit(data, STEP, PROTO + LOOP % (len(ids), ROW) + LOAD % ",".join(map(str, ids)))
    if unit.name == "native.c":
        data = edit(data, "\nint main(void)\n{\n", "\nextern void tb_opening_load(void);\nint main(void)\n{\n    tb_opening_load();\n")
        return edit(data, "(11*JP_PROMPT_TOKENS+1+12*steps)", "(11*(JP_PROMPT_TOKENS-tb_opening)+1+12*steps)") \
            .replace("static const int prompt[]={", "extern unsigned tb_opening;\nstatic const int prompt[]={", 1)
    return data


def main(log, out, ids="31899,4,25"):
    parts = dict((int(i), h) for i, h in re.findall(r"TBDS,OPENING,i=(\d+),([0-9a-f]{64})", open(log, errors="replace").read()))
    ids = [int(i) for i in ids.split(",")]
    rows = "".join(parts[i] for i in sorted(parts))
    if len(rows) != 2 * len(ids) * ROW * LAYERS:
        raise ValueError(f"{len(rows) // 2} bytes in the log")
    json.dump(dict(ids=ids, rows=rows), open(out, "w"))


if __name__ == "__main__":
    main(*sys.argv[1:])

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
