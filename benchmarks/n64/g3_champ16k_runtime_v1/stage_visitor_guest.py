"""Stage the proven sustained G3 guest scheduler as an interactive driver."""
from pathlib import Path
import argparse
import re

def once(s, old, new):
    if s.count(old)!=1: raise ValueError('guest source drift: '+old[:80])
    return s.replace(old,new)

def strip_visitor_engram_evidence(main):
    """Visitor never sets eng_timed: keep live math, discard benchmark snapshots."""
    assignments = re.findall(r'\beng_timed\s*=(?!=)\s*([^;]+);', main)
    if not assignments or any(value.strip() != 'false' for value in assignments):
        raise ValueError('visitor Engram evidence may be live')
    start = 'static bool engram_real(stream_context *s) {'
    end = '\n#endif\n/* Called when layer-pass 1'
    if main.count(start) != 1 or main.count(end) != 1:
        raise ValueError('Engram source drift')
    left, rest = main.split(start, 1)
    body, right = rest.split(end, 1)
    body = once(body, 'int32_t *q6 = eng_timed ? eng_q6[j] : eng_q6_pre;',
                'int32_t *q6 = eng_q6_pre;')
    body = once(body, 'float *xo = eng_timed ? eng_xa[j] : eng_xtmp;',
                'float *xo = eng_xtmp;')
    snapshot_start = '    if (eng_timed) {\n        for (unsigned r = 0; r < X5E_LOOKUPS; ++r) memcpy(eng_rows[j][r]'
    snapshot_end = '    float *xo = eng_xtmp;'
    if body.count(snapshot_start) != 1 or body.count(snapshot_end) != 1:
        raise ValueError('Engram snapshot source drift')
    before, after = body.split(snapshot_start, 1)
    _, after = after.split(snapshot_end, 1)
    body = before + snapshot_end + after
    return left + start + body + end + right

def stage(main, driver):
    start='    heap_peak = rdram_peak = heap_samples = 0; w7_window_prints = 0;'
    end='    /* All 128 prompt inputs and 127 generated inputs use real SD Engram. */'
    if main.count(start)!=1 or main.count(end)!=1: raise ValueError('guest prologue drift')
    body=main.split(start,1)[1].split(end,1)[0]
    body=start+'\n'+body
    # The visitor owns a separate interactive display after bootstrap.
    status = '    x5_screen.phase="PREFILL"; x5_screen.token=0; x5_screen.tokens=prompt_len; t64_status_update(&x5_screen);\n'
    has_status = status in body
    if has_status:
        body=once(body, status, '')
    body=once(body,'stream.total_loads = (uint64_t)LOADS_PER_STEP * 255u;',
                    'stream.total_loads = (uint64_t)LOADS_PER_STEP * VISITOR_CONTEXT;')
    # BRAM is not enabled on this driver. This block cannot be compiled into
    # the interactive path without a prompt-length-aware BRAM implementation.
    body=once(body,'if (cfg->policy == POL_SD_BRAM && !x5b_schedule_valid(LOADS_PER_STEP)) {',
                   'if (cfg->policy == POL_SD_BRAM && !x5b_schedule_valid(LOADS_PER_STEP)) {')
    body=body.replace('return CASE_FAIL;', 'goto fail;')
    body=body.replace('bram_prompt_len=prompt_len;', 'bram_prompt_len=0;')
    driver=once(driver,'    /* VISITOR_RESET_BODY */',body.rstrip())
    main=once(main,'int main(void) {',driver+'\nvoid visitor_ui_run(void);\nint main(void) {')
    start='    wait_ms(5000); sample_heap();'
    end=('failed:\n    x5_screen.phase="FAILED"; x5_screen.reason="RUNTIME"; t64_status_update(&x5_screen);'
         if has_status else 'failed:')
    if main.count(start)!=1 or main.count(end)!=1: raise ValueError('guest bootstrap drift')
    left,rest=main.split(start,1); _,right=rest.split(end,1)
    main=left+'    if (!visitor_guest_configure()) goto failed;\n'
    if has_status: main+='    t64_status_close();\n'
    main+='    visitor_ui_run();\n'
    if has_status: main+='    t64_status_init("visitor", T64_SOURCE_SHA);\n'
    main+='    goto failed;\nfailed:\n'+right
    # Synthetic scripted prompts never feed the interactive driver: reset binds
    # sd_ids to visitor_sd_history before the first token.
    if main.count('sd_ids=visitor_sd_history;') != 1:
        raise ValueError('visitor SD history binding drift')
    prompts_start = '    void *prompts = NULL; size_t prompts_n = 0;'
    prompts_end = '    sd_ids = pb + 20;\n'
    if main.count(prompts_start) != 1 or main.count(prompts_end) != 1:
        raise ValueError('visitor synthetic prompt bootstrap drift')
    before, remainder = main.split(prompts_start, 1)
    _, after = remainder.split(prompts_end, 1)
    main = before + after
    # The BE source is temporary; the native float copy is the live asset.
    main = once(main, '    if (!engram_norms) goto failed;',
                '    if (!engram_norms) { free(norms_raw); goto failed; }')
    main = once(main,
                '    for (unsigned i = 0; i < 2 * X5E_VEC; ++i) engram_norms[i] = rdf32be((const uint8_t *)norms_raw + 4 * i);',
                '    for (unsigned i = 0; i < 2 * X5E_VEC; ++i) engram_norms[i] = rdf32be((const uint8_t *)norms_raw + 4 * i);\n    free(norms_raw);')
    return strip_visitor_engram_evidence(main)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('guest',type=Path); p.add_argument('output',type=Path)
    a=p.parse_args(); driver=(Path(__file__).parent/'visitor_guest_driver.inc').read_text()
    a.output.write_text(stage(a.guest.read_text(),driver))
if __name__=='__main__': main()
