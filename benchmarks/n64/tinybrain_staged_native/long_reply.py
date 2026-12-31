"""Replies past the plan's 11 measured steps, up to 128 tokens with the prompt.

The step ledgers keep their size: steps after the last slot reuse that slot, so its
counters add up those steps. Every token's ID, time and right expert guesses are kept
and printed as TOKENS, TICKS and RIGHT lines.

The first pass takes at most 32 tokens. The rest of a longer prompt runs as decode
steps whose predictions are ignored; `forced` on the REPLY line counts them, and the
reply starts with the prediction of the last one."""
from mixed_direct_build import edit

LINE = 16


FIRST = 32


def apply(data, prompt, total=128, hint=True, rest=()):
    limit = total - prompt - 1  # the prompt step gives the first reply token
    if limit < 12:
        raise ValueError("no room for a longer reply")
    data = edit(data, "static int decode_workload(int first,int tokens[JP_STEP_CAP],",
                f"enum {{ LR_CAP={limit} }};\n"
                f"enum {{ LR_FORCED={len(rest)} }};\n"
                f"static const uint16_t lr_rest[LR_FORCED+1]={{{','.join(map(str, [*rest, 0]))}}};\n"
                "static struct { uint32_t tick; uint16_t id; uint8_t right; } lr[LR_CAP];\n"
                "static unsigned lr_slot(unsigned i) { return i<JP_BOUNDARIES-1 ? i : JP_BOUNDARIES-1; }\n"
                "static unsigned lr_right(void);\nstatic void lr_again(void);\n"
                "static int decode_workload(int first,int tokens[JP_STEP_CAP],")
    data = edit(data, "    int input=first;\n", "    int input=LR_FORCED ? lr_rest[0] : first;\n")
    data = edit(data, "while (*steps<JP_STEP_CAP && !TB_IS_STOP(input)) {",
                "while (*steps<LR_CAP && (*steps<LR_FORCED || !TB_IS_STOP(input))) {\n"
                "        uint64_t from=get_ticks(); unsigned right=lr_right();")
    data = edit(data, "        tokens[(*steps)++]=output;\n        boundary(2+*steps);\n",
                """        if (*steps<JP_STEP_CAP) tokens[*steps]=output;
        lr[*steps].right=lr_right()-right;
        lr[*steps].id=output;
        ++*steps;
        bool more=*steps<LR_CAP && (*steps<LR_FORCED || !TB_IS_STOP(output)) && output>=0 && output<TB_VOCAB;
        if (more && *steps>=JP_STEP_CAP) { boundary(JP_PHASES); lr_again(); }
        else boundary(lr_slot(2+*steps));
        lr[*steps-1].tick=get_ticks()-from;
""")
    data = edit(data, "        input=output;\n", "        input=*steps<LR_FORCED ? lr_rest[*steps] : output;\n")
    data = edit(data, "static void sample(unsigned i)\n{\n", """static void lr_again(void) { jo_layers[JP_STEP_CAP-1]=0; }
static unsigned lr_right(void) { return RIGHT; }
static void lr_report(int first,unsigned steps)
{
    debugf(TAG ",REPLY,prompt=%u,steps=%u,first=%d,forced=%u\\n",JP_PROMPT_TOKENS,steps,first,(unsigned)LR_FORCED);
    for (unsigned kind=0;kind<3;kind++)
        for (unsigned i=0;i<steps;i+=LINE) {
            char text[LINE*11+1]; unsigned at=0;
            for (unsigned j=i;j<steps && j<i+LINE;j++)
                at+=snprintf(text+at,sizeof text-at," %lu",
                    (unsigned long)(kind==0 ? lr[j].id : kind==1 ? lr[j].tick : lr[j].right));
            debugf(TAG ",%s,i=%u,%s\\n",kind==0 ? "TOKENS" : kind==1 ? "TICKS" : "RIGHT",i,text+1);
        }
}
static void sample(unsigned i)
{
""".replace("LINE", str(LINE)).replace("RIGHT; }", "ve_total[rh.phase].right; }" if hint else "0; }"))
    data = edit(data, "unsigned end=2+steps,", "unsigned end=lr_slot(2+steps),")
    data = edit(data, "stop=TB_IS_STOP(steps ? tokens[steps-1] : first);",
                "stop=TB_IS_STOP(steps ? lr[steps-1].id : first);")
    data = edit(data, "for (unsigned s=0;s<steps;++s)", "for (unsigned s=0;s<steps && s<JP_STEP_CAP;++s)")
    return edit(data, '    debugf(TAG ",IDS,prefill=', '    lr_report(first,steps);\n    debugf(TAG ",IDS,prefill=')


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
