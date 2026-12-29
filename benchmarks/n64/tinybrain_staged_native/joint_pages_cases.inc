static int step(void *context, const struct jg_action *a)
{
    (void)a;
    ++*(unsigned *)context;
    return JG_DONE;
}

int main(void)
{
    struct jg_cursor s;
    struct jg_cart cart[2];
    struct jg_ram ram;
    unsigned calls=0;
    cart[0]=cart[1]=(struct jg_cart){0};
    jg_init(&s,16,cart,2,&ram,1);
    assert(jg_run(&s,jg_gate_early,sizeof jg_gate_early/sizeof *jg_gate_early,
                  step,&calls)==JG_BAD && calls==3 && s.sd);

    struct jg_action alias[3];
    for (unsigned i=0;i<3;i++) alias[i]=jg_gate_early[i];
    alias[2].cart=alias[0].cart;
    cart[0]=cart[1]=(struct jg_cart){0};
    jg_init(&s,16,cart,2,&ram,1);
    jg_enable_detached_sd(&s);
    calls=0;
    assert(jg_run(&s,alias,3,step,&calls)==JG_BAD && calls==2 && !s.sd);

    cart[0]=cart[1]=(struct jg_cart){0};
    jg_init(&s,16,cart,2,&ram,1);
    jg_enable_detached_sd(&s);
    calls=0;
    assert(jg_run(&s,jg_gate_early,sizeof jg_gate_early/sizeof *jg_gate_early,
                  step,&calls)==JG_DONE && calls==16*6);
    puts("C consumer rejected an unopted early PI and overwrite of held READY");
}
/* Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79 */
