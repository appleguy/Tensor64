/* Native HOST oracle for the lane-sum signature: builds the four ROM fixtures exactly as the ROM does (fixture.h),
 * computes the C reference signature (sigref.h) and prints it so test_sigref.py can compare it with the independent
 * Python reference. Does not execute the RSP. */
#include <stdint.h>
#include <stdio.h>
#include "fixture.h"
#include "sigref.h"

int main(void)
{
    for (unsigned f = 0; f < 4; ++f) {
        init_fixture(f);
        uint8_t sig[48];
        t64_lanesum_ref(dmem + WEIGHT, sig);
        printf("HOST_SIG fixture=%u sig=", f);
        for (unsigned i = 0; i < 48; ++i) printf("%02x", sig[i]);
        printf("\n");
    }
    printf("HOST_LANESUM_ORACLE DONE fixtures=4\n");
    return 0;
}
