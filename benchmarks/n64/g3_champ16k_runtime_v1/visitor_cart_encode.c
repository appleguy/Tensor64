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
/* ASCII projection of the LFM3 Split regex in the teacher-matched 2/4/8K
 * assets. Order matters: contractions precede prefixed letters, and the
 * whitespace/newline branch ends at the last CR/LF, not the last space. */
static unsigned lfm3_segment(const uint8_t *s, unsigned n) {
    if (s[0]=='\'') {
        static const char *suffix[]={"s","t","re","ve","m","ll","d"};
        for (unsigned i=0;i<7;i++) {
            unsigned k=0;
            while (suffix[i][k] && k+1<n &&
                   (s[k+1] | 32u)==(unsigned char)suffix[i][k]) k++;
            if (!suffix[i][k]) return k+1;
        }
    }
    unsigned p=cls(s[0])!=1 && cls(s[0])!=2 && s[0]!='\r' && s[0]!='\n';
    unsigned i=p;
    while (i<n && cls(s[i])==1) i++;
    if (i>p) return i;
    if (cls(s[0])==2) {
        i=1; while (i<n && i<3 && cls(s[i])==2) i++;
        return i;
    }
    p=s[0]==' ';
    i=p; while (i<n && cls(s[i])==3) i++;
    if (i>p) {
        while (i<n && (s[i]=='\r' || s[i]=='\n')) i++;
        return i;
    }
    unsigned newline=0;
    for (i=0;i<n && cls(s[i])==0;i++)
        if (s[i]=='\r' || s[i]=='\n') newline=i+1;
    if (newline) return newline;
    if (i<n && i>1) return i-1;
    return i ? i : 1;
}

#ifdef VISITOR_LFM3_UTF8
#include "visitor_lfm3_classes.inc"

/* Return bytes consumed, or zero for NUL, noncanonical or truncated UTF-8. */
static unsigned scalar(const uint8_t *s, unsigned n, uint32_t *cp) {
    if (!n || !s[0]) return 0;
    if (s[0]<128) { *cp=s[0]; return 1; }
    unsigned a=s[0], k;
    if (a>=0xc2 && a<=0xdf) { k=2; a&=31; }
    else if (a>=0xe0 && a<=0xef) { k=3; a&=15; }
    else if (a>=0xf0 && a<=0xf4) { k=4; a&=7; }
    else return 0;
    if (k>n) return 0;
    for (unsigned i=1;i<k;i++) {
        if ((s[i]&0xc0)!=0x80) return 0;
        a=(a<<6)|(s[i]&63);
    }
    if ((k==3 && a<0x800) || (k==4 && a<0x10000) ||
        (a>=0xd800 && a<=0xdfff) || a>0x10ffff) return 0;
    *cp=a;
    return k;
}

static unsigned unicode_class(uint32_t cp) {
    unsigned lo=0, hi=sizeof lfm3_classes / sizeof lfm3_classes[0];
    while (lo<hi) {
        unsigned mid=lo+(hi-lo)/2;
        if (lfm3_classes[mid]>>2 <= cp) lo=mid+1;
        else hi=mid;
    }
    return lo ? lfm3_classes[lo-1]&3u : 3u;
}

/* Input is prevalidated; advance in bytes, but match the regex in scalars. */
static unsigned lfm3_utf8_segment(const uint8_t *s, unsigned n) {
    if (s[0]=='\'') {
        static const char *suffix[]={"s","t","re","ve","m","ll","d"};
        for (unsigned j=0;j<7;j++) {
            unsigned i=1, k=0;
            for (;suffix[j][k] && i<n;k++) {
                uint32_t cp=0;
                unsigned len=scalar(s+i,n-i,&cp);
                if (cp==0x17f) cp='s';
                if ((cp | 32u)!=(unsigned char)suffix[j][k]) break;
                i+=len;
            }
            if (!suffix[j][k]) return i;
        }
    }
    uint32_t cp=0;
    unsigned first=scalar(s,n,&cp), type=unicode_class(cp);
    unsigned prefix=(type!=1 && type!=2 && cp!='\r' && cp!='\n') ? first : 0;
    unsigned i=prefix;
    while (i<n) {
        unsigned len=scalar(s+i,n-i,&cp);
        if (unicode_class(cp)!=1) break;
        i+=len;
    }
    if (i>prefix) return i;
    if (type==2) {
        for (i=first, prefix=1;i<n && prefix<3;prefix++) {
            unsigned len=scalar(s+i,n-i,&cp);
            if (unicode_class(cp)!=2) break;
            i+=len;
        }
        return i;
    }
    prefix=(s[0]==' ');
    for (i=prefix;i<n;) {
        unsigned len=scalar(s+i,n-i,&cp);
        if (unicode_class(cp)!=3) break;
        i+=len;
    }
    if (i>prefix) {
        while (i<n && (s[i]=='\r' || s[i]=='\n')) i++;
        return i;
    }
    unsigned newline=0, last=0;
    for (i=0;i<n;) {
        unsigned len=scalar(s+i,n-i,&cp);
        if (unicode_class(cp)!=0) break;
        last=i;
        i+=len;
        if (cp=='\r' || cp=='\n') newline=i;
    }
    if (newline) return newline;
    if (i<n && last) return last;
    return i ? i : first;
}
#endif

enum segment_kind { BYTELEVEL, SUPERBPE, LFM3_MERGE_ONLY, LFM3 };
static int input_valid(const uint8_t *s, unsigned n, enum segment_kind kind) {
#ifdef VISITOR_LFM3_UTF8
    if (kind==LFM3) {
        for (unsigned i=0;i<n;) {
            uint32_t cp;
            unsigned len=scalar(s+i,n-i,&cp);
            if (!len) return 0;
            i+=len;
        }
        return 1;
    }
#else
    (void)kind;
#endif
    for (unsigned i=0;i<n;i++) if (!s[i] || s[i]>=128) return 0;
    return 1;
}
#ifdef VISITOR_SUPERBPE_HEAP
/* Experimental until physical stack and timing validation.
 * One live heap entry per left node. Position order breaks rank ties exactly
 * as the original left-to-right scan; only neighbors change after a merge. */
typedef struct {
    uint32_t id, rank, merged;
    uint16_t prev, next, pos;
} merge_node;
#define NONE 512u
typedef struct { merge_node node[512]; uint16_t heap[512]; unsigned size; } merge_queue;
static int earlier(merge_queue *q, unsigned a, unsigned b) {
    return q->node[a].rank < q->node[b].rank ||
        (q->node[a].rank == q->node[b].rank && a < b);
}
static void swap_heap(merge_queue *q, unsigned a, unsigned b) {
    unsigned x=q->heap[a], y=q->heap[b]; q->heap[a]=y; q->heap[b]=x;
    q->node[x].pos=(uint16_t)b; q->node[y].pos=(uint16_t)a;
}
static void remove_heap(merge_queue *q, unsigned node) {
    unsigned i=q->node[node].pos;
    if (i==NONE) return;
    q->node[node].pos=NONE;
    --q->size;
    if (i==q->size) return;
    q->heap[i]=q->heap[q->size]; q->node[q->heap[i]].pos=(uint16_t)i;
    while (i && earlier(q,q->heap[i],q->heap[(i-1)/2])) {
        unsigned p=(i-1)/2; swap_heap(q,i,p); i=p;
    }
    for (;;) {
        unsigned l=2*i+1, r=l+1, best=i;
        if (l<q->size && earlier(q,q->heap[l],q->heap[best])) best=l;
        if (r<q->size && earlier(q,q->heap[r],q->heap[best])) best=r;
        if (best==i) break;
        swap_heap(q,i,best); i=best;
    }
}
static int update_heap(visitor_cart *cart, merge_queue *q, unsigned i) {
    remove_heap(q,i);
    unsigned next=q->node[i].next;
    if (next==NONE) return 1;
    uint32_t id, rank;
    int status=visitor_cart_pair(cart,q->node[i].id,q->node[next].id,&id,&rank);
    if (status<0) return 0;
    if (!status) return 1;
    q->node[i].rank=rank; q->node[i].merged=id;
    unsigned p=q->size++; q->heap[p]=(uint16_t)i; q->node[i].pos=(uint16_t)p;
    while (p && earlier(q,q->heap[p],q->heap[(p-1)/2])) {
        unsigned parent=(p-1)/2; swap_heap(q,p,parent); p=parent;
    }
    return 1;
}
static unsigned super_merge(visitor_cart *cart, const uint8_t *s, unsigned n,
                            uint32_t *out, unsigned capacity) {
    merge_queue q; q.size=0;
    for (unsigned i=0;i<n;i++) {
        q.node[i].prev=(uint16_t)(i ? i-1 : NONE);
        q.node[i].next=(uint16_t)(i+1<n ? i+1 : NONE);
        q.node[i].pos=NONE;
        if (!visitor_cart_byte_id(cart,s[i],&q.node[i].id)) return 0;
    }
    for (unsigned i=0;i<n;i++) if (!update_heap(cart,&q,i)) return 0;
    while (q.size) {
        unsigned a=q.heap[0], b=q.node[a].next, prev=q.node[a].prev, next=q.node[b].next;
        uint32_t id=q.node[a].merged;
        remove_heap(&q,a); remove_heap(&q,b);
        q.node[a].id=id; q.node[a].next=(uint16_t)next;
        if (next!=NONE) q.node[next].prev=(uint16_t)a;
        if (prev!=NONE && !update_heap(cart,&q,prev)) return 0;
        if (!update_heap(cart,&q,a)) return 0;
    }
    unsigned count=0;
    for (unsigned i=0;i!=NONE;i=q.node[i].next) {
        if (count==capacity) return 0;
        out[count++]=q.node[i].id;
    }
    return count;
}
#endif
static unsigned encode_span_mode(visitor_cart *cart, const uint8_t *s, size_t n,
                                  uint32_t *out, unsigned capacity, enum segment_kind kind,
                                  uint32_t rows_off, uint32_t rows_count);
unsigned visitor_cart_encode_span(visitor_cart *cart, const uint8_t *s, size_t n,
                                  uint32_t *out, unsigned capacity) {
    if (!cart || cart->size!=visitor_cart_base_extent(cart)) return 0;
    return encode_span_mode(cart,s,n,out,capacity,BYTELEVEL,0,0);
}
static unsigned encode_span_mode(visitor_cart *cart, const uint8_t *s, size_t n,
                                  uint32_t *out, unsigned capacity, enum segment_kind kind,
                                  uint32_t rows_off, uint32_t rows_count) {
    if (!cart || !s || !out || !n || n>512) return 0;
    if (!input_valid(s,(unsigned)n,kind)) return 0;
    unsigned count=0, off=0;
    while (off<n) {
        const uint8_t *span=s+off;
        unsigned rest=(unsigned)n-off;
        unsigned len=
#ifdef VISITOR_LFM3_UTF8
                     kind==LFM3 ? lfm3_utf8_segment(span,rest) :
#endif
                     kind==SUPERBPE ? super_segment(span,rest) :
                     (kind==LFM3 || kind==LFM3_MERGE_ONLY)
                         ? lfm3_segment(span,rest) : segment(span,rest);
        if (kind==LFM3) {
            uint32_t id;
            int status=visitor_cart_lfm3_whole(cart,rows_off,rows_count,span,len,&id);
            if (status<0) return 0;
            if (status) {
                if (count>=capacity) return 0;
                out[count++]=id; off+=len; continue;
            }
        }
        unsigned used=len;
#ifdef VISITOR_SUPERBPE_HEAP
        if (kind==SUPERBPE) {
            unsigned got=super_merge(cart,s+off,len,out+count,capacity-count);
            if (!got) return 0;
            count+=got; off+=len; continue;
        }
#endif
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
                             uint32_t *out, unsigned capacity, enum segment_kind kind) {
    if (!cart || !s || !out || !n || n>512) return 0;
    if (!input_valid(s,(unsigned)n,kind)) return 0;
    uint32_t rows_off=0, rows_count=0;
    if (kind==LFM3) {
        if (!visitor_cart_lfm3_index(cart,&rows_off,&rows_count)) return 0;
    } else if (cart->size!=visitor_cart_base_extent(cart)) return 0;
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
            unsigned got=encode_span_mode(cart,s+off,first-off,out+count,capacity-count,kind,rows_off,rows_count);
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
    return encode_mode(c,s,n,out,cap,BYTELEVEL);
}
unsigned visitor_cart_encode_superbpe(visitor_cart *c, const uint8_t *s, size_t n, uint32_t *out, unsigned cap) {
    return encode_mode(c,s,n,out,cap,SUPERBPE);
}
unsigned visitor_cart_encode_lfm3_merge_only(visitor_cart *c, const uint8_t *s, size_t n, uint32_t *out, unsigned cap) {
    return encode_mode(c,s,n,out,cap,LFM3_MERGE_ONLY);
}
unsigned visitor_cart_encode_lfm3(visitor_cart *c, const uint8_t *s, size_t n, uint32_t *out, unsigned cap) {
    return encode_mode(c,s,n,out,cap,LFM3);
}
