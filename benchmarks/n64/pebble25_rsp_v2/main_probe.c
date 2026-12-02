/* Minimal boot probe: does this build reach main at all? */
#include <libdragon.h>

int main(void)
{
    debug_init_usblog();
    debug_init_emulog(); /* Ares IS-Viewer channel; EMU evidence only. */
    debugf("T64PB,PROBE,stage=debug_ready\n");
    for (;;)
        wait_ms(1000);
}
