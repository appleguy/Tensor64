#include <assert.h>
#include <stdio.h>

static uint8_t oracle[WINDOW*SECTOR];

int main(void)
{
    unsigned used=0,native=0,total=0;
    for (unsigned shape=0;shape<sizeof sizes/sizeof sizes[0];++shape) {
        unsigned positions[3]={0};
        for (unsigned rep=0;rep<PAIRS;++rep) {
            const struct request first=request_at(shape*6+rep*3);
            for (unsigned position=0;position<3;++position) {
                const struct request r=request_at(first.id+position);
                const char *order="dsf";
                const char *arm=strchr(order,r.arm);
                assert(arm && *arm && r.offset==rep*CAPACITY && r.sectors==sizes[shape]);
                assert(r.rep==rep && allowed(FIRST_LBA+r.offset,r.sectors));
                assert(r.sectors*SECTOR<STAGE_BYTES);
                positions[arm-order]+=position;
                struct lease slot={.lba=FIRST_LBA+r.offset,.sectors=r.sectors,.tag=r.id+1};
                assert(!matches(&slot,r));
                slot.valid=true;
                assert(matches(&slot,r) && !matches(&slot,request_at(first.id+(position+1)%3)));
                native+=r.arm=='d' ? (r.sectors+15)/16 : 0;
                total+=r.sectors*SECTOR;
                ++used;
            }
        }
        for (unsigned i=0;i<3;++i)
            assert(positions[i]==2);
    }
    assert(used==CASES && CASES==90 && native==162 && total==3674112);
    assert(!allowed(FIRST_LBA-1,1) && !allowed(FIRST_LBA,0));
    assert(!allowed(FIRST_LBA+WINDOW-255,256) && !allowed(UINT32_MAX,1));
    assert(allowed(FIRST_LBA+WINDOW-256,256));
    assert(!choose_poison(oracle));
    for (unsigned i=0;i<WINDOW;++i) {
        oracle[i*SECTOR]=(uint8_t)(i>>8);
        oracle[i*SECTOR+1]=(uint8_t)i;
    }
    assert(choose_poison(oracle)==1024);
    printf("T64STF_HOST cases=%u native_chunks=%u payload_bytes=%u tags=pass bounds=pass poison=pass\n",
           used,native,total);
}
