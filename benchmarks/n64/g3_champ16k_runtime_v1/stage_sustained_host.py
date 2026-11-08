"""Stage a full-bank, free-running CPU oracle from the pinned real replay.

The 128-token prompt and 128 outputs occupy 255 KV positions. Every consumed
prompt/generated token receives its own full SOL11 bank lookup/update.
"""
from pathlib import Path


def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('sustained replay source drift: ' + old[:100])
    return s.replace(old, new, 1)


def stage(path: Path):
    s = path.read_text()
    s = replace_once(s, 'static const uint8_t *g_fused, *g_rows;', '''static const uint8_t *g_fused, *g_rows;
static uint8_t sustained_rows[X5E_LOOKUPS * X5R_ROW_BYTES];
static uint8_t sustained_ids[2 * 256];
static FILE *sustained_bank;

/* File offsets are logical bank offsets, independent of physical extents. */
static bool sustained_load_rows(unsigned pos) {
    uint32_t cur = ((uint32_t)sustained_ids[2*pos] << 8) | sustained_ids[2*pos+1];
    uint32_t p1 = pos ? (((uint32_t)sustained_ids[2*(pos-1)] << 8) | sustained_ids[2*(pos-1)+1]) : X5R_SENTINEL;
    uint32_t p2 = pos >= 2 ? (((uint32_t)sustained_ids[2*(pos-2)] << 8) | sustained_ids[2*(pos-2)+1]) : X5R_SENTINEL;
    for (unsigned j=0; j<X5E_LOOKUPS; ++j) {
        uint32_t idx=x5r_row_index(j,p2,p1,cur);
        uint32_t start=j < 4 ? j*(uint32_t)X5R_SECTORS_O2 : 4u*X5R_SECTORS_O2+(j-4)*X5R_SECTORS_O3;
        long offset=(long)(start+idx/(uint32_t)X5R_PER_SECTOR)*512L + (long)(idx%(uint32_t)X5R_PER_SECTOR)*(long)X5R_ENTRY_STRIDE;
        if (fseek(sustained_bank,offset,SEEK_SET) || fread(sustained_rows+j*X5R_ROW_BYTES,1,X5R_ROW_BYTES,sustained_bank)!=X5R_ROW_BYTES) return false;
    }
    return true;
}''')
    s = replace_once(s, 'size_t wn = 0, pn = 0, fn = 0, nn = 0, rn = 0;', 'size_t wn = 0, pn = 0, fn = 0, nn = 0;')
    s = replace_once(s, '*norms = read_file(argv[4], &nn), *rows = read_file(argv[5], &rn);', '*norms = read_file(argv[4], &nn);\n    uint8_t *rows = sustained_rows; sustained_bank = fopen(argv[5], "rb");')
    s = replace_once(s, 'if (!weights || !prompts || !fused || !norms || !rows || pn < 276', 'if (!weights || !prompts || !fused || !norms || !sustained_bank || E_CTX < 255 || pn < 276')
    s = replace_once(s, ' || rn != 4 * X5E_LOOKUPS * X5R_ROW_BYTES', '')
    start = '    const uint8_t *ids = prompts + 20; int token = 0;'
    end = '    free(weights); free(prompts); free(fused); free(norms); free(rows);'
    if s.count(start) != 1 or s.count(end) != 1: raise ValueError('sustained main source drift')
    before, rest = s.split(start, 1); _, after = rest.split(end, 1)
    s = before + '''    memcpy(sustained_ids, prompts + 20, 256);
    int token = 0;
    for (unsigned pos=0; pos<255; ++pos) {
        unsigned id = ((unsigned)sustained_ids[2*pos] << 8) | sustained_ids[2*pos+1];
        if (!sustained_load_rows(pos)) return 9;
        g_tok_pass=0; g_timed=0; memset(g_crc,0,sizeof g_crc); g_rewritten=0;
        token=e_step(&m,&s,&be,id,pos>=127);
        if (token < 0) return 10;
        if (pos>=127) {
            unsigned out=pos-127;
            sustained_ids[2*(pos+1)]=(uint8_t)((unsigned)token>>8);
            sustained_ids[2*(pos+1)+1]=(uint8_t)token;
            printf("%u %u %u %08x %08x %08x %08x %08x %u\\n", out,id,(unsigned)token,
                   e_crc32_be_floats(s.logits,E_VOCAB),g_crc[0],g_crc[1],g_crc[2],g_crc[3],g_rewritten);
        }
    }
    if (s.pos != 255) return 11;
    fclose(sustained_bank);
    free(weights); free(prompts); free(fused); free(norms);''' + after
    path.write_text(s)
