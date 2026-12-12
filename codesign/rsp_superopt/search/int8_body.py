"""int8-packed weight variant of the Batch loop body.

Weight staging changes from int4 (one 16-bit lane = four codes of one row) to
int8 (one 16-bit lane = two codes of one row, unsigned excess-128).  The MAC
chain, bias and Q15 scale reconstruct the same signed dot, so the tile output
is bit-identical to the int4 kernel for the same codes; only the DMEM weight
blob, the bias constant and the $v24 mask differ.  Weight bytes per 32-row x
64-K tile double (1 KiB -> 2 KiB); vector instructions per iteration fall by
16 (8.7%).

Per 16 K: 8 LQV + 8 VAND + 8 VMUDL + 16 MAC = 40, versus int4's 4 LQV + 24
unpack + 16 MAC = 44.  The unpack VMUDL still clobbers ACC, so the four 16-K
merges per iteration stay.
"""

BIAS_SCALE = 128                 # int8 excess-128 code bias
BYTE_MASK = 0x00FF               # $v24 for this arm
T8_STRIDE = 512                  # weight bytes per 8-row iteration


def chains():
    a = []
    for g in range(4):           # four 16-K chains per iteration
        base = g * 128
        for m in range(8):       # 8 LQV of 16 B = 16 K x 8 rows
            a.append(f'lqv $v{2*m+1:02d}, 0, {base + 16*m:#x}, t8')
        for m in range(8):       # high byte = even column, low byte = odd column
            a.append(f'vmudl $v{2*m:02d}, $v{2*m+1:02d}, $v26')
        for m in range(8):
            a.append(f'vand $v{2*m+1:02d}, $v{2*m+1:02d}, $v24')
        # $v00..$v15 are K0..K15 of the chain in order.
        # Two activation vectors per chain: (2g) and (2g+1).
        first, second = 16 + 2*g, 17 + 2*g
        a.append(f'vmudh $v28, $v00, $v{first}.e0')
        for k in range(1, 16):
            reg = first if k < 8 else second
            a.append(f'vmadh $v28, $v{k:02d}, $v{reg}.e{k % 8}')
        if g == 0:
            a.append('vsar $v29, COP2_ACC_MD')
            a.append('vsar $v30, COP2_ACC_HI')
        else:
            a.append('vsar $v28, COP2_ACC_MD')
            a.append('vsar $v31, COP2_ACC_HI')
            a.append('vaddc $v29, $v29, $v28')
            a.append('vadd  $v30, $v30, $v31')
    return a


def body(incumbent_assembly):
    """Replace the weight-load/unpack/MAC region of the incumbent body.

    The incumbent's bias + Q15 scale + loop tail (from `mtc2 t2`) is reused
    unchanged apart from the weight-pointer stride.
    """
    tail = list(incumbent_assembly[190:])
    tail = [s.replace('addiu t8, 256', f'addiu t8, {T8_STRIDE}') for s in tail]
    return chains() + tail


if __name__ == '__main__':
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'verify'))
    from target import incumbent
    a = body(incumbent('batch').assembly)
    print(json.dumps({'arm': 'int8-packed', 'instructions': len(a), 'body_bytes': 4*len(a)}))
