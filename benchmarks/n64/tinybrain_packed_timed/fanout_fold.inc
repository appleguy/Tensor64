static struct {
    unsigned drained,begin[8],end[8];
} folded[TIMED_CASES];

static __attribute__((noinline)) void activate_rows(const float *gate,float *up,int count)
{
    /* NATIVE */
}

static void activate_pair(unsigned row,unsigned count)
{
    folded[used].begin[row/64]=tbpt_count()-start;
    for (unsigned t=0;t<2;++t)
        activate_rows(outputs[t].ffn.gate,outputs[t].ffn.up+row,count);
    folded[used].end[row/64]=tbpt_count()-start;
}

static void emit_folds(unsigned k)
{
    for (unsigned i=0;i<(variant(k)?8u:1u);++i)
        debugf("TBPT,FOLD,k=%u,row=%u,n=%u,begin=%u,end=%u,drained=%u\n",
               k,64*i,variant(k)?64u:512u,folded[k].begin[i],folded[k].end[i],folded[k].drained);
}

static bool check_fold(unsigned k,unsigned t)
{
    /* Independent, untimed native-row results. Keep the control's unused
       gate suffix poisoned in the compact arm. */
    float gate[512],up[512];
    for (unsigned i=0;i<8;++i) {
        memcpy(gate+64*i,ref[t][i],256);
        memcpy(up+64*i,ref[t][8+i],256);
    }
    activate_rows(gate,up,512);
    for (unsigned j=0;j<512;++j) {
        float v=outputs[t].ffn.up[j];
        if (!isfinite(v) || bits(v)!=bits(up[j])) return false;
        runs[k].witness[t]=runs[k].witness[t]*33u+bits(v);
        unsigned expected_gate=variant(k)?(j<64?bits(gate[448+j]):0xa5a5a5a5u):bits(gate[j]);
        if (bits(outputs[t].ffn.gate[j])!=expected_gate) return false;
    }
    return true;
}
