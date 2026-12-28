
#line 1 "host.inc"
static bool verify_scores(int live)
{
    float control[GROUP*CAP];
    for (int kv = 0; kv < KV; ++kv) {
        const float *q = query+kv*GROUP*WIDTH;
        expanded_keys(q,kv,live,0);
        memcpy(control,scores,sizeof control);
        tiled_keys(q,kv,live);
        for (int h = 0; h < GROUP; ++h)
            for (int i = 0; i < live; ++i)
                if (bits_of(scores[h*CAP+i]) != bits_of(control[h*CAP+i]))
                    return false;
    }
    return true;
}
