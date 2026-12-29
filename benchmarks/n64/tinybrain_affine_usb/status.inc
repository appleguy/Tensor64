/* Transport and status only. These functions run outside every paired window. */
#define ROM_NAME "tinybrain_affine_usb"
static void print_idle(unsigned bad)
{
    const unsigned sp = *SP_STATUS;
    const bool idle = (sp & SP_STATUS_HALTED) && !(sp & DMA_BUSY);
    if (idle)
        t64_status_idle(NULL, ROM_NAME, BUILD_ID, bad ? "FAILED" : "AFFINE DONE");
    debugf("TBAQ,IDLE,sp=0x%08x,idle=%u,bad=%u\n", sp, (unsigned)idle, bad);
}

static __attribute__((noreturn)) void fail_idle(void)
{
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
    print_idle(1);
    for (;;) {}
}
