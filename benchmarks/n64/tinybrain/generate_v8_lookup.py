"""Validate a packed V8 JSON manifest from stdin; emit a C11 lookup header."""
import json
import sys

ROLES = {'attn_q':1,'attn_k':2,'attn_v':3,'attn_output':4,
         'ffn_gate_exps':5,'ffn_up_exps':6,'ffn_down_exps':7}
FORMATS = {'v6c-q4-k-slab8-be-half-v1':1, 'v6c-q6-k-slab8-be-half-v1':2,
           'v6r-q8-64x768-slab8-le-half-v1':3}


def band_key(layer, role, expert, row):
    """V8's tied head borrows the expert field for its vocabulary rows."""
    if any(type(x) is not int for x in (layer, role, expert, row)):
        raise ValueError("integer V8 band fields required")
    if not (0 <= layer < 256 and 0 <= role < 16 and 0 <= expert < 256):
        raise ValueError("V8 layer, role or expert exceeds key width")
    if role == 0 and (layer or expert):
        raise ValueError("the tied head has no layer or expert")
    bits = 12 if role else 20
    if not 0 <= row < 1 << bits:
        raise ValueError(f"V8 role {role} row {row} exceeds {bits}-bit row field")
    return layer << 24 | role << 20 | expert << 12 | row


def band_fields(key):
    if type(key) is not int or not 0 <= key < 1 << 32:
        raise ValueError("expected a 32-bit V8 band key")
    layer, role = key >> 24, key >> 20 & 15
    if role:
        return layer, role, key >> 12 & 255, key & 4095
    if layer:
        raise ValueError("the tied head has no layer")
    return 0, 0, 0, key & ((1 << 20) - 1)


def generate(m):
    if m.get('schema') != 'tensor64-packed-v8-v1' or m.get('sector_bytes') != 512 or m.get('tied_embedding_head') != 'token_embd.weight':
        raise ValueError('wrong manifest schema')
    variant = m.get('source_variant')
    if variant not in (None, 'v8-tied-plus-six-down-q4'):
        raise ValueError('unknown V8 source variant')
    combined = variant == 'v8-tied-plus-six-down-q4'
    end = 0
    ids, found, raw = set(), {}, {}
    for x in m['extents']:
        name, expert, start = x['name'], x['expert'], x['row_start']
        expected_id = f"{name}:{expert if expert is not None else '-'}:{start}"
        if x['id'] != expected_id or expected_id in ids:
            raise ValueError('invalid or duplicate ID')
        ids.add(expected_id)
        o,p,v,n = (x[k] for k in ('offset','payload_offset','valid_bytes','padded_bytes'))
        if any(type(i) is not int for i in (o,p,v,n,start)) or o != end or o % 512 or p != o or v <= 0 or n != (v+511)//512*512:
            raise ValueError('invalid extent')
        end = o+n
        if end > m['image_bytes']:
            raise ValueError('extent out of bounds')
        rawrole = None
        if name == 'gguf_metadata': rawrole, rawlayer, cols, rows = 4, 0, v, 1
        elif name == 'output_norm.weight': rawrole, rawlayer, cols, rows = 0, 0, 768, 1
        elif name.startswith('blk.'):
            parts = name.split('.')
            rawroles = {'attn_norm':1, 'ffn_norm':2, 'ffn_gate_inp':3}
            if len(parts) == 4 and parts[1].isdigit() and parts[2] in rawroles and parts[3] == 'weight':
                rawrole, rawlayer, cols = rawroles[parts[2]], int(parts[1]), 768
                rows = 24 if rawrole == 3 else 1
        if rawrole is not None:
            key = (rawlayer, rawrole)
            if (rawlayer >= 12 or expert is not None or start != 0 or x['cols'] != cols
                    or x['rows'] != rows or x['format'] != 'gguf-native-le-v1'
                    or (rawrole != 4 and v != cols*rows*4) or key in raw):
                raise ValueError('invalid raw extent')
            raw[key] = (o//512,v,n,cols,rows)
            continue
        if name == 'token_embd.weight':
            layer, role, ex, total, width, band, fmt = 0,0,0,32000,768,104,1 if combined else 2
            if expert is not None: raise ValueError('head expert')
        elif name.startswith('blk.') and name.endswith('.weight'):
            parts=name.split('.')
            if len(parts)!=4 or not parts[1].isdigit(): raise ValueError('bad name')
            layer=int(parts[1]); role=ROLES.get(parts[2])
            if role is None: continue
            if not 0 <= layer < 12: raise ValueError('bad layer')
            ex = expert if role >= 5 else 0
            if (role >= 5 and (type(ex) is not int or not 0<=ex<24)) or (role < 5 and expert is not None): raise ValueError('bad expert')
            total = 256 if role in (2,3) else 512 if role in (5,6) else 768
            width = 512 if role==7 else 768
            band=64
            fmt=3 if role==3 else 2 if role==7 and not combined and not (layer<9 and layer%3) else 1
        else:
            continue
        rows=min(band,total-start)
        if start<0 or start>=total or start%band or x['rows']!=rows or x['cols']!=width or FORMATS.get(x['format'])!=fmt:
            raise ValueError('bad geometry or format')
        size = rows//8 * (width//256) * {1:1184,2:1680,3:2176}[fmt]
        if v != size: raise ValueError('bad packet size')
        key=(layer,role,ex,start)
        if key in found: raise ValueError('duplicate key')
        found[key]=(o//512,v,n,width,rows,fmt)
    if end != m['image_bytes']: raise ValueError('image length mismatch')
    expected={(0,0,0,s) for s in range(0,32000,104)}
    for layer in range(12):
        for role in range(1,8):
            total=256 if role in (2,3) else 512 if role in (5,6) else 768
            for ex in range(24 if role>=5 else 1):
                expected.update((layer,role,ex,s) for s in range(0,total,64))
    if found.keys()!=expected: raise ValueError('missing or extra bands')
    raw_expected = {(0,0),(0,4)} | {(layer,role) for layer in range(12) for role in (1,2,3)}
    if raw.keys() != raw_expected: raise ValueError('missing or extra raw extents')
    entries=[]
    for (layer,role,ex,start),(sector,v,n,cols,rows,fmt) in sorted(found.items()):
        key=band_key(layer,role,ex,start)
        entries.append(f'{{{key}u,{sector}u,{v}u,{n}u,{cols}u,{rows}u,{fmt}u}}')
    raw_entries = [f'{{{layer}u,{role}u,{sector}u,{v}u,{n}u,{cols}u,{rows}u}}'
                   for (layer,role),(sector,v,n,cols,rows) in sorted(raw.items())]
    return HEADER.replace('/* ENTRIES */',',\n'.join(entries)).replace('/* RAW ENTRIES */',',\n'.join(raw_entries))

HEADER = r'''/* Generated from tensor64-packed-v8-v1.
 * sector is image-relative; payload_in_sector is relative to that sector.
 * The backing span is padded_bytes from sector*512; valid_bytes begin at
 * sector*512+payload_in_sector. Padding in this manifest is zero.
 * Head uses layer=expert=0; attention roles use expert=0. row_start must
 * name a real band. Embedding tile_offset is relative to its payload.
 * Formats: Q4 V6C, Q6 V6C with original BE HALF, Q8 V6R with LE HALF.
 */
#ifndef T64_V8_LOOKUP_H
#define T64_V8_LOOKUP_H
#include <stdint.h>
#include <stddef.h>
enum v8_role { V8_HEAD,V8_ATTN_Q,V8_ATTN_K,V8_ATTN_V,V8_ATTN_O,V8_GATE,V8_UP,V8_DOWN };
enum v8_format { V8_Q4=1,V8_Q6_HALF=2,V8_Q8_V6R=3,V8_RAW_LE=4 };
enum v8_raw_role { V8_OUTPUT_NORM,V8_ATTN_NORM,V8_FFN_NORM,V8_ROUTER,V8_METADATA };
struct v8_band { uint32_t sector; uint16_t payload_in_sector,cols,rows; uint32_t valid_bytes,padded_bytes; uint8_t format; };
struct v8_entry { uint32_t key,sector,valid,padded; uint16_t cols,rows; uint8_t format; };
static const struct v8_entry v8_entries[] = {
/* ENTRIES */
};
struct v8_raw_entry { unsigned layer,role; uint32_t sector,valid,padded,cols,rows; };
static const struct v8_raw_entry v8_raw_entries[] = {
/* RAW ENTRIES */
};
/* Output norm and metadata require layer 0. Metadata is original GGUF
 * header: its tensor directory offsets do not describe the packed image.
 * Its byte count may exceed uint16; use valid_bytes rather than cols. */
static int v8_raw_lookup(unsigned layer, enum v8_raw_role role, struct v8_band *out) {
 if(!out || layer>=12 || (unsigned)role>V8_METADATA || ((role==V8_OUTPUT_NORM || role==V8_METADATA) && layer)) return -1;
 for(size_t i=0;i<sizeof(v8_raw_entries)/sizeof(v8_raw_entries[0]);i++) {
  const struct v8_raw_entry *e=&v8_raw_entries[i];
  if(e->layer==layer && e->role==(unsigned)role) {
   *out=(struct v8_band){e->sector,0,e->cols>65535?0:(uint16_t)e->cols,(uint16_t)e->rows,e->valid,e->padded,V8_RAW_LE}; return 0;
  }
 }
 return -1;
}
static int v8_lookup(unsigned layer, enum v8_role role, unsigned expert, unsigned row_start, struct v8_band *out) {
 if (!out || layer>=12 || (unsigned)role>7 || expert>=24 || row_start>=(role==V8_HEAD ? 32000u : 4096u) || (role==V8_HEAD && (layer || expert)) || (role>V8_HEAD && role<V8_GATE && expert)) return -1;
 uint32_t key=(layer<<24)|((unsigned)role<<20)|(expert<<12)|row_start;
 size_t lo=0,hi=sizeof(v8_entries)/sizeof(v8_entries[0]);
 while(lo<hi) {size_t mid=lo+(hi-lo)/2; if(v8_entries[mid].key<key) lo=mid+1; else hi=mid;}
 if(lo==sizeof(v8_entries)/sizeof(v8_entries[0]) || v8_entries[lo].key!=key) return -1;
 const struct v8_entry *e=&v8_entries[lo]; *out=(struct v8_band){e->sector,0,e->cols,e->rows,e->valid,e->padded,e->format}; return 0;
}
static inline unsigned v8_embedding_tile_bytes(unsigned format) {
 return format==V8_Q4 ? 1184 : format==V8_Q6_HALF ? 1680 : 0;
}
static int v8_embedding(unsigned token,unsigned slab,struct v8_band *out,uint32_t *tile_offset,unsigned *lane) {
 if(token>=32000 || slab>=3 || !out || !tile_offset || !lane) return -1;
 unsigned start=token/104*104, within=token-start;
 if(v8_lookup(0,V8_HEAD,0,start,out)) return -1;
 unsigned tile=v8_embedding_tile_bytes(out->format);
 if(!tile || within>=out->rows) return -1;
 uint32_t at=(slab*(out->rows/8)+within/8)*tile;
 if(at+tile>out->valid_bytes) return -1;
 *tile_offset=at; *lane=within%8; return 0;
}
#endif
'''

if __name__=='__main__':
    print(generate(json.load(sys.stdin)))

# Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24
