#include "plan.h"
#include <assert.h>
#include <stdio.h>

static uint8_t oracle[WINDOW*SECTOR];

int main(void)
{
    unsigned callbacks=0,native=0,total=0;
    for (unsigned i=0;i<CASES;++i) {
        struct request r=request_at(i);
        const struct request mate=request_at(i^1);
        assert(r.offset==mate.offset && r.sectors==mate.sectors &&
               r.rep==mate.rep && r.arm!=mate.arm);
        assert(allowed(FIRST_LBA+r.offset,r.sectors));
        assert(r.sectors*SECTOR<STAGE_BYTES);
        struct lease slot={.lba=FIRST_LBA+r.offset,.sectors=r.sectors,.tag=r.id+1};
        assert(!matches(&slot,r));
        slot.valid=true;
        assert(matches(&slot,r) && !matches(&slot,mate));
        if (r.arm=='d') {
            ++callbacks;
            native+=(r.sectors+15)/16;
        }
        total+=r.sectors*SECTOR;
    }
    assert(callbacks==12 && native==100 && total==1585152);
    assert(!allowed(FIRST_LBA-1,1) && !allowed(FIRST_LBA,0));
    assert(!allowed(FIRST_LBA,257) && !allowed(FIRST_LBA+WINDOW-255,256));
    assert(allowed(FIRST_LBA+WINDOW-256,256));
    assert(!allowed(UINT32_MAX,1));
    assert(!choose_poison(oracle));
    for (unsigned i=0;i<WINDOW;++i) {
        oracle[i*SECTOR]=(uint8_t)(i>>8);
        oracle[i*SECTOR+1]=(uint8_t)i;
    }
    assert(choose_poison(oracle)==1024);
    printf("T64STG_HOST cases=%u native_chunks=%u payload_bytes=%u tags=pass bounds=pass poison=pass\n",
           CASES,native,total);
}
