enum { Q_BYTES=28416, V_BYTES=52224, N_QK=16, N_BAND=21, V0=16, V1, V2, V3, O0,
       PAGE=0x20000, TRAIN_ASSET=0x81000, RELOC=0x01bc0000, TRAIN_CART=0x10000000,
       QK_MASK=0xffff, V_MASK=15, BYTES=611328, LENS=24, TRAIN_GUARD=64, CASES=10 };
static const char arms[] = "lttltlltlt";
typedef struct { unsigned band,src,off,n; } cut;
#define P(b,s,o,n) {b,0x##s-RELOC,o,n}
static const cut cuts[] = {
    P(0,1c60000,0,Q_BYTES),
    P(1,1c66f00,0,Q_BYTES), P(2,1c6de00,0,Q_BYTES), P(3,1c74d00,0,Q_BYTES),
    P(4,1c7bc00,0,17408), P(4,1c80000,17408,11008),
    P(5,1c82b00,0,Q_BYTES), P(6,1c89a00,0,Q_BYTES), P(7,1c90900,0,Q_BYTES),
    P(8,1c97800,0,Q_BYTES), P(9,1ca0000,6400,22016), P(9,1c9e700,0,6400),
    P(10,1ca5600,0,Q_BYTES), P(11,1cac500,0,Q_BYTES), P(12,1cb3400,0,Q_BYTES),
    P(13,1cba300,0,23808), P(13,1cc0000,23808,4608),
    P(14,1cc1200,0,Q_BYTES), P(15,1cc8100,0,Q_BYTES), P(V0,1ccf000,0,V_BYTES),
    P(V1,1ce0000,17408,34816), P(V1,1cdbc00,0,17408),
    P(V2,1ce8800,0,V_BYTES), P(V3,1cf5400,0,44032), P(V3,1d00000,44032,8192),
    P(O0,1d02000,0,Q_BYTES),
};
#undef P
static const uint8_t first[] = {0,1,2,3,4,6,7,8,9,10,12,13,14,15,17,18,19,20,22,23,25,26};
static const uint8_t train[] = {
    20,1,2, 3,4,21,
    22,5,6, 7,8,9,
    23,10,11, 12,13,24,
    14,15,16, 17,18,25,
};
static const unsigned landing[] = {0x28ab80,0x64ff00,0x27df00,0x477f00,0x641f00};
static const unsigned capacity[] = {Q_BYTES,V_BYTES,V_BYTES,V_BYTES,V_BYTES};
_Static_assert(sizeof cuts/sizeof cuts[0] == 26 && sizeof train == LENS &&
               sizeof first == N_BAND+1 && sizeof arms-1 == CASES, "two prelandings");
_Static_assert(0x27df00+V_BYTES+2*TRAIN_GUARD == 0x28ab80, "V2 and Q/K have separate guards");

static bool is_v(unsigned band)
{
    return band >= V0 && band <= V3;
}

static unsigned slot_for(unsigned band, bool grouped)
{
    if (is_v(band))
        return band == V0 ? 4 : band-V0;
    return grouped || band == O0 ? 0 : band%4;
}

static unsigned size_for(unsigned band)
{
    return is_v(band) ? V_BYTES : Q_BYTES;
}

static bool geometry(void)
{
    for (unsigned i=0;i<5;++i) {
        if ((landing[i]|capacity[i])&63u)
            return false;
        for (unsigned j=0;j<i;++j)
            if (landing[i]-TRAIN_GUARD < landing[j]+capacity[j]+TRAIN_GUARD &&
                landing[j]-TRAIN_GUARD < landing[i]+capacity[i]+TRAIN_GUARD)
                return false;
    }
    uint32_t seen=0;
    unsigned total=0;
    for (unsigned b=0; b<N_BAND; ++b) {
        unsigned bytes=0;
        for (unsigned i=first[b]; i<first[b+1]; ++i) {
            const cut p=cuts[i];
            if (p.band!=b || !p.n || (p.src|p.off|p.n)&63u || p.src<TRAIN_ASSET ||
                p.src%PAGE+p.n>PAGE || p.off+p.n>size_for(b))
                return false;
            bytes+=p.n;
            for (unsigned j=0; j<i; ++j) {
                const cut q=cuts[j];
                if ((p.src < q.src+q.n && q.src < p.src+p.n) ||
                    (p.band==q.band && p.off < q.off+q.n && q.off < p.off+p.n))
                    return false;
            }
        }
        if (bytes!=size_for(b))
            return false;
    }
    for (unsigned s=0; s<sizeof train; ++s) {
        unsigned i=train[s];
        if (i>=sizeof cuts/sizeof cuts[0] || i==0 || cuts[i].band==V0 || seen&(1u<<i))
            return false;
        seen|=1u<<i;
        total+=cuts[i].n;
    }
    return total==BYTES && seen==(((1u<<26)-1) ^ 1u ^ (1u<<19));
}
