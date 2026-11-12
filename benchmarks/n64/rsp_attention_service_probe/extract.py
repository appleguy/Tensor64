#!/usr/bin/env python3
"""Extract the exact attention setup, compute chunk, and DMA-out instruction sequences for probe arms."""
from pathlib import Path
import re

SOURCE = Path(__file__).resolve().parent.parent / "kernels/rsp_attention_kv.S"


def extract(text):
    key = text.split("KeyDot_Run:", 1)[1].split("ValueDot_Run:", 1)[0]
    value = text.split("ValueDot_Run:", 1)[1]
    def one(pattern, body):
        matches = re.findall(pattern, body, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError("production instruction sequence missing or ambiguous")
        return matches[0]
    # Keep production instruction order, including explicit hazard nops. The
    # harness must bind KA/KO to its own aligned DMEM and initialize registers.
    ka = one(r"( li t0,KA\n(?: lqv \$v(?:1[6-9]|2[0-3]),0,\d+,t0\n){8})", key)
    ko = one(r"( vxor \$v00,\$v00,\$v00\n li t0,KO\n(?: nop\n){3}(?: sqv \$v00,0,\d+,t0\n){16})", value)
    dma_pattern = r"( move s0,s2\n li s4,KO\n li t0,(?:511|255)\n move t1,zero\n jal DMAOut\n nop\n)"
    key_dma, value_dma = one(dma_pattern, key), one(dma_pattern, value)
    if ([int(x) for x in re.findall(r"lqv \$v\d+,0,(\d+),t0", ka)] != list(range(0, 128, 16)) or
            [int(x) for x in re.findall(r"sqv \$v00,0,(\d+),t0", ko)] != list(range(0, 256, 16))):
        raise ValueError("unexpected vector layout")
    if "li t0,511" not in key_dma or "li t0,255" not in value_dma:
        raise ValueError("unexpected output lengths")

    start = key.find("addiu t9,KO\n") + len("addiu t9,KO\n")
    end = key.find("#endif\n") + len("#endif\n")
    chunk_raw = key[start:end]
    chunk = chunk_raw.replace(" addiu s6,-1\n bnez s6,.Lk_chunk\n nop\n", "")

    return {"ka_vector_load": ka, "ko_result_init": ko,
            "output_512": key_dma, "output_256": value_dma,
            "attention_chunk": chunk}


def main():
    import json
    print(json.dumps(extract(SOURCE.read_text()), indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
