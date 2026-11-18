import ctypes as c
import struct
import subprocess

import numpy as np

from experiments.t64_quality import link_d640_mixed_guest as guest
from experiments.t64_quality.test_assemble_d640_mixed_q15 import fixture


def test_target_repack_and_gap(tmp_path):
    _, _, (mixed, layers, _) = fixture()
    packed, counts = guest.paired_guest_group(mixed)
    assert counts == [1,13]
    assert packed[:8] == guest.GUEST_MAGIC
    for mats,tail,exp in layers:
        for d in mats:
            assert packed[d.scale_off:d.scale_off+d.scale_bytes] == mixed[d.scale_off:d.scale_off+d.scale_bytes]
            codes=packed[d.code_off:d.code_off+d.code_bytes]
            if d.bits==3:
                assert codes == mixed[d.code_off:d.code_off+d.code_bytes]
            else:
                # The fixture has repeated legacy nibbles; low paired lanes
                # retain the nibble, high lanes are sign-centered via XOR 8.
                groups=np.frombuffer(codes, np.uint8).reshape(-1,64,8)
                raw=mixed[d.code_off]
                for lane,nibble in [(0,raw & 15),(1,raw >> 4)]:
                    assert np.all(groups[:,lane::2,:] == (((nibble ^ 8)<<4) | nibble))
        assert packed[tail:exp] == mixed[tail:exp]
        nibble=mixed[exp] & 15
        assert packed[exp] == (((nibble ^ 8)<<4) | nibble)
    gapped=guest.add_last_layer_gap(packed,4096)
    before,after=guest.ranges_for({'x5v6_core_4.bin':gapped})['x5v6_core_4.bin'][1:]
    assert after[0]-before[1]==4096 and gapped[after[0]:]==packed[before[1]:]

    # Exercise the exact C header reader compiled into main.c, with only a
    # 64-byte buffer plus the externally advertised full asset length.
    src=tmp_path/'reader.c'
    src.write_text(r'''
#include <stdbool.h>
#include <stdint.h>
#define X5V6_MOE_E 10
#define X5V6_MOE_EXPERT 512
#define X5V6_FFN_DATA_PAD 0
enum { E_D=640,E_F=576,E_LAYERS=10,E_NMAT=7,
       X5_GROUPS=5,LAYERS_PER_GROUP=2,LOOPS_PER_GROUP=2 };
typedef struct { unsigned rows, cols; const uint8_t *codes,*scales; } e_mat;
typedef struct { int16_t act[640]; } e_quant;
static struct { e_mat w[10][7]; } model;
typedef struct {
    uint32_t file_bytes,layer_off[2],layer_bytes[2],expert_off[2],expert_bytes[2];
    uint8_t packed_mask[2];
} core_image;
static uint32_t rd32be(const uint8_t *p) {
    return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3];
}
#include "d640_mixed_guest.h"
unsigned parse(uint8_t *hdr, unsigned len) {
    core_image im={.file_bytes=len};
    return mixed_directory(&im,hdr) && im.packed_mask[0]==1 ? im.layer_off[1] : 0;
}
''')
    so=tmp_path/'reader.so'
    subprocess.run(['cc','-std=c11','-shared','-fPIC','-I'+str(guest.HERE),str(src),'-o',str(so)],check=True)
    read=c.CDLL(str(so)).parse
    read.argtypes=[c.c_void_p,c.c_uint]
    read.restype=c.c_uint
    assert read(c.create_string_buffer(bytes(gapped[:64]),64),len(gapped))==after[0]
    bad=bytearray(gapped[:64])
    struct.pack_into('>I',bad,56,4097)
    assert read(c.create_string_buffer(bytes(bad),64),len(gapped))==0
    assert read(c.create_string_buffer(mixed[:64],64),len(mixed))==0
