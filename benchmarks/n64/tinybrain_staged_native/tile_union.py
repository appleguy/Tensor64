"""Leave tile 1's residual and x live, lend only its expired union to late attention."""
from mixed_direct_build import edit
def apply(unit,data):
    if unit.name!='tinybrain.c':return data
    return edit(data,"""        ram[0]=(uint8_t *)(tile+2);             /* hint() uses the second */
        length[0]=sizeof tile-2*sizeof tile[0];""","""        /* A decode job still uses tile[1].residual and tile[1].x. */
        const unsigned used=sizeof tile[0]+__builtin_offsetof(struct token_state,attn);
        ram[0]=(uint8_t *)&tile+used;
        length[0]=sizeof tile-used;""")
# t64-kernels-astra GPT-6 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
