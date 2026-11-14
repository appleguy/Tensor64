"""Opt-in full-context attention commands with exact 128-position RSP subpasses.

The two 128-position key dot subpasses still write separately to the original
raw slices. Value subpasses independently zero KO, DMA their original two
raw outputs, and preserve the CPU's checked 64-bit sum and softmax order.
"""
def _once(s: str, old: str, new: str, label: str) -> str:
    if s.count(old) != 1:
        raise ValueError(f"attention fusion source drift: {label}, count={s.count(old)}")
    return s.replace(old, new, 1)


def patch_rsp(blob: bytes) -> bytes:
    s = blob.decode("ascii")
    s = _once(s,
        "KeyDot_Run:\n move s5,a0\n",
        "KeyDot_Run:\n srl k0,a3,8  # 128=legacy; 256=second 128-position subpass\n move s5,a0\n",
        "key ABI")
    s = _once(s,
        " move s0,s2\n li s4,KO\n li t0,511\n move t1,zero\n jal DMAOut\n nop\n move ra,s7\n jr ra\n nop\nValueDot_Run:",
        " move s0,s2\n li s4,KO\n li t0,511\n move t1,zero\n jal DMAOut\n nop\n beqz k0,.Lk_fused_done\n nop\n move k0,zero\n addiu s2,512\n li s6,16\n move s0,s5\n li s4,KW0\n li t0,511\n move t1,zero\n jal DMAInAsync\n nop\n addiu s5,512\n li s3,KW0\n li s1,KW1\n b .Lk_chunk\n nop\n.Lk_fused_done:\n move ra,s7\n jr ra\n nop\nValueDot_Run:",
        "key second half")
    s = _once(s,
        "ValueDot_Run:\n move s5,a0\n",
        "ValueDot_Run:\n sltiu k0,a3,257  # old a3=128; fused a3=second output address\n xori k0,k0,1\n move k1,a3\n move s5,a0\n",
        "value ABI")
    s = _once(s,
        " lqv $v24,0,0,t0\n vxor $v00,$v00,$v00\n li t0,KO\n",
        " lqv $v24,0,0,t0\n.Lv2_reset_result:\n vxor $v00,$v00,$v00\n li t0,KO\n",
        "value reset label")
    s = _once(s,
        " bnez s6,.Lv2_chunk\n nop\n move s0,s2\n li s4,KO\n li t0,255\n move t1,zero\n jal DMAOut\n nop\n move ra,s7\n jr ra\n nop\n",
        " bnez s6,.Lv2_chunk\n nop\n move s0,s2\n li s4,KO\n li t0,255\n move t1,zero\n jal DMAOut\n nop\n beqz k0,.Lv2_fused_done\n nop\n move k0,zero\n move s2,k1\n move s0,a1\n addiu s0,256\n li s4,KA\n li t0,255\n move t1,zero\n jal DMAIn\n nop\n li s6,8\n b .Lv2_reset_result\n nop\n.Lv2_fused_done:\n move ra,s7\n jr ra\n nop\n",
        "value second half")
    return s.encode("ascii")


def patch_pipeline(blob: bytes) -> bytes:
    s = blob.decode("ascii")
    s = _once(s,
        """    G3SA_B(G3SA_KSUB); for (unsigned half=0; half<2; half++)
        rspq_write(kv_overlay, 0, w7_phys24(s->kc[l][h/4]+half*128*E_HD),
                   w7_phys24(s->qcodes+h*E_HD),
                   w7_phys24(raw+h*E_CTX*2+half*128*2), 128);""",
        """    G3SA_B(G3SA_KSUB); rspq_write(kv_overlay, 0, w7_phys24(s->kc[l][h/4]),
               w7_phys24(s->qcodes+h*E_HD),
               w7_phys24(raw+h*E_CTX*2), E_CTX);""",
        "key producer")
    s = _once(s,
        """        for (unsigned half=0; half<2; half++)
            rspq_write(kv_overlay, 1, w7_phys24(s->vc[l][h/4]+half*128*E_HD),
                       w7_phys24(s->wcodes+h*E_CTX+half*128),
                       w7_phys24((half?g3_val_second:g3_val_first)+h*E_HD*2), 128);""",
        """        rspq_write(kv_overlay, 1, w7_phys24(s->vc[l][h/4]),
                   w7_phys24(s->wcodes+h*E_CTX),
                   w7_phys24(g3_val_first+h*E_HD*2),
                   w7_phys24(g3_val_second+h*E_HD*2));""",
        "value producer")
    return s.encode("ascii")
