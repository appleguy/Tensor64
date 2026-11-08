#ifndef G2B_SELECT
#define G2B_SELECT(model, state, greedy) (greedy)
#endif
    memcpy(sustained_ids, prompts + 20, 256);
    const char *np=getenv("G2B_PROMPT_LEN"), *cp=getenv("G2B_CAP"), *ep=getenv("G2B_EOS");
    if (!np || !cp || !ep) return 12;
    unsigned plen=(unsigned)strtoul(np,NULL,10), cap=(unsigned)strtoul(cp,NULL,10), eos=(unsigned)strtoul(ep,NULL,10);
    if (!plen || plen>128 || !cap || plen+cap>257 || eos>=E_VOCAB) return 12;
    for (unsigned pos=0; pos<plen+cap-1; ++pos) {
        unsigned id=((unsigned)sustained_ids[2*pos]<<8)|sustained_ids[2*pos+1];
        if (!sustained_load_rows(pos)) return 9;
        g_tok_pass=0;g_timed=0;memset(g_crc,0,sizeof g_crc);g_rewritten=0;
        int token=e_step(&m,&s,&be,id,pos>=plen-1); if (token<0) return 10;
        if (pos>=plen-1) {
            token=G2B_SELECT(&m,&s,token); if (token<0 || token>=E_VOCAB) return 13;
            printf("%u\n",(unsigned)token);
            if ((unsigned)token==eos) break;
            if (pos+1<256) { sustained_ids[2*(pos+1)]=(uint8_t)((unsigned)token>>8); sustained_ids[2*(pos+1)+1]=(uint8_t)token; }
        }
    }
    fclose(sustained_bank);
