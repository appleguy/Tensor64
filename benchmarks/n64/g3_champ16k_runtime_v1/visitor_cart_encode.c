#include "visitor_cart_encode.h"
#include <string.h>

static int cls(unsigned c) {
    if ((c>='A' && c<='Z') || (c>='a' && c<='z')) return 1;
    if (c>='0' && c<='9') return 2;
    if (c==' ' || c=='\n' || c=='\r' || c=='\t' || c=='\v' || c=='\f') return 0;
    return 3;
}
static unsigned segment(const uint8_t *s, unsigned n) {
    if (s[0]=='\'') {
        static const char *suffix[]={"s","t","re","ve","m","ll","d"};
        for (unsigned i=0;i<7;i++) {
            size_t k=strlen(suffix[i]);
            if (n>=k+1 && !memcmp(s+1,suffix[i],k)) return (unsigned)k+1;
        }
    }
    unsigned skip=s[0]==' ' && n>1 && cls(s[1])!=0 ? 1u : 0u;
    int type=cls(s[skip]); unsigned i=skip+1;
    while (i<n && cls(s[i])==type) i++;
    if (type==0 && i<n && i>1) i--;
    return i;
}
/* ASCII projection of SuperBPE's stage-two Split regex. Return the next
 * isolated match or the unmatched prefix, preserving regex alternative order. */
static unsigned super_match(const uint8_t *s, unsigned n) {
    if (cls(s[0])==2) {
        unsigned i=1; while (i<n && i<3 && cls(s[i])==2) i++;
        return i;
    }
    unsigned p=(s[0]==' ' && n>1) ? 1 : 0, i=p;
    while (i<n && cls(s[i])==3) i++;
    if (i-p>=2) {
        while (i<n && (s[i]=='\r' || s[i]=='\n' || s[i]=='/')) i++;
        return i;
    }
    if (s[0]==' ') {
        i=1; while (i<n && s[i]==' ') i++;
        if (i==n || cls(s[i])==0) return i;
        if (i>1) return i-1;
    }
    return 0;
}
static unsigned super_segment(const uint8_t *s, unsigned n) {
    unsigned match=super_match(s,n);
    if (match) return match;
    for (unsigned i=1;i<n;i++) if (super_match(s+i,n-i)) return i;
    return n;
}
static unsigned encode_span_mode(visitor_cart *cart, const uint8_t *s, size_t n,
                                  uint32_t *out, unsigned capacity, int superbpe);
unsigned visitor_cart_encode_span(visitor_cart *cart, const uint8_t *s, size_t n,
                                  uint32_t *out, unsigned capacity) {
    return encode_span_mode(cart,s,n,out,capacity,0);
}
static unsigned encode_span_mode(visitor_cart *cart, const uint8_t *s, size_t n,
                                  uint32_t *out, unsigned capacity, int superbpe) {
    if (!cart || !s || !out || !n || n>512) return 0;
    for (size_t i=0;i<n;i++) if (!s[i] || s[i]>=128) return 0;
    unsigned count=0, off=0;
    while (off<n) {
        unsigned len=superbpe ? super_segment(s+off,(unsigned)n-off) : segment(s+off,(unsigned)n-off), used=len;
        uint32_t ids[512];
        for (unsigned j=0;j<len;j++)
            if (!visitor_cart_byte_id(cart,s[off+j],&ids[j])) return 0;
        for (;;) {
            uint32_t best=UINT32_MAX, merged=0; unsigned at=0; int found=0;
            for (unsigned j=0;j+1<used;j++) {
                uint32_t rank, id;
                int status=visitor_cart_pair(cart,ids[j],ids[j+1],&id,&rank);
                if (status<0) return 0;
                if (status && rank<best) { best=rank; at=j; merged=id; found=1; }
            }
            if (!found) break;
            ids[at]=merged;
            memmove(ids+at+1,ids+at+2,(used-at-2)*sizeof ids[0]); used--;
        }
        if (used>capacity-count) return 0;
        memcpy(out+count,ids,used*sizeof ids[0]); count+=used; off+=len;
    }
    return count;
}

static unsigned encode_mode(visitor_cart *cart, const uint8_t *s, size_t n,
                             uint32_t *out, unsigned capacity, int superbpe) {
    if (!cart || !s || !out || !n || n>512) return 0;
    for (size_t i=0;i<n;i++) if (!s[i] || s[i]>=128) return 0;
    unsigned count=0, off=0;
    while (off<n) {
        size_t first=n, best_len=0; uint32_t best_id=0;
        uint8_t special[512];
        for (uint32_t i=0;i<cart->special_count;i++) {
            size_t len; uint32_t id;
            if (!visitor_cart_special_id(cart,i,&id) ||
                !visitor_cart_piece(cart,id,special,sizeof special,&len) || !len) return 0;
            if (len>n-off) continue;
            for (size_t pos=off;pos+len<=n && pos<=first;pos++) {
                if (!memcmp(s+pos,special,len)) {
                    if (pos<first || len>best_len) { first=pos; best_len=len; best_id=id; }
                    break;
                }
            }
        }
        if (first>off) {
            unsigned got=encode_span_mode(cart,s+off,first-off,out+count,capacity-count,superbpe);
            if (!got) return 0;
            count+=got; off=(unsigned)first;
        }
        if (first==n) break;
        if (count>=capacity) return 0;
        out[count++]=best_id; off+=(unsigned)best_len;
    }
    return count;
}

unsigned visitor_cart_encode(visitor_cart *c, const uint8_t *s, size_t n, uint32_t *out, unsigned cap) {
    return encode_mode(c,s,n,out,cap,0);
}
unsigned visitor_cart_encode_superbpe(visitor_cart *c, const uint8_t *s, size_t n, uint32_t *out, unsigned cap) {
    return encode_mode(c,s,n,out,cap,1);
}
