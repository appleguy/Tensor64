#ifndef TINYBRAIN_STAGE_PLAN_H
#define TINYBRAIN_STAGE_PLAN_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum {
    SECTOR=512, WINDOW=2048, FILE_SECTOR=4896, FIRST_LBA=6888736,
    CAPACITY=256, STAGE_BYTES=CAPACITY*SECTOR, CART=0x12000000,
    PAIRS=4, CASES=24, GUARD=16,
};

struct request { unsigned id, sectors, offset, rep; char arm; };
static const unsigned sizes[] = {204,158,25};
static const char arms[] = "dssdsdds";

static inline struct request request_at(unsigned id)
{
    const unsigned rep=(id%8)/2;
    return (struct request){
        .id=id,.sectors=sizes[id/8],.offset=rep*CAPACITY,.rep=rep,.arm=arms[id%8]
    };
}

static inline bool allowed(uint32_t lba, unsigned sectors)
{
    return sectors && sectors<=CAPACITY && lba>=FIRST_LBA &&
        lba-FIRST_LBA<=WINDOW-sectors;
}

struct lease { uint32_t lba; unsigned sectors, tag; bool valid; };

static inline bool matches(const volatile struct lease *slot, struct request r)
{
    return slot->valid && slot->lba==FIRST_LBA+r.offset &&
        slot->sectors==r.sectors && slot->tag==r.id+1;
}

static inline unsigned choose_poison(const uint8_t *oracle)
{
    for (unsigned off=4*CAPACITY;off+CAPACITY<=WINDOW;++off) {
        bool distinct=true;
        for (unsigned p=0;p<PAIRS && distinct;++p) {
            for (unsigned n=0;n<sizes[0] && distinct;++n)
                distinct=memcmp(oracle+(off+n)*SECTOR,oracle+(p*CAPACITY+n)*SECTOR,SECTOR)!=0;
        }
        if (distinct)
            return off;
    }
    return 0;
}

_Static_assert(CART % STAGE_BYTES == 0 && PAIRS * CAPACITY + CAPACITY <= WINDOW,
               "window and landing geometry");
#endif
