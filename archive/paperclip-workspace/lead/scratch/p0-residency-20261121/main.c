/* P0 residency smoke: proves the libdragon prefix links a real 8 MiB ROM and
 * exposes the linker-owned heap symbols the residency check needs.
 * This is NOT the Pebble layout; the Co-design C lane's layout source replaces
 * the body below. Keep this file small so the map stays readable.
 */
#include <libdragon.h>

/* Linker-defined (n64.ld); not in a public header, so declare them here. */
extern char __bss_end[];
extern char __heap_top[];
extern unsigned int __heap_total_size;

int main(void) {
    /* Read these from the ELF with mips64-elf-nm; P0 needs no console run. */
    volatile unsigned int heap_total = __heap_total_size;
    volatile unsigned int bss_end   = (unsigned int)(uintptr_t)__bss_end;
    volatile unsigned int heap_top  = (unsigned int)(uintptr_t)__heap_top;
    return (int)(heap_total + bss_end + heap_top) & 0;
}
