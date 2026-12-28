"""Generate HCG in memory with the same four HGS images, DMA payload and Q4 oracle."""
from pathlib import Path
import importlib.util
import sys

HERE=Path(__file__).resolve().parent
HGS=HERE.parent/"haidass_gate_sweep"
spec=importlib.util.spec_from_file_location("hgs",HGS/"generate.py")
hgs=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hgs)
once,part=hgs.once,hgs.part


def render(stage):
    source=hgs.render(stage).replace("HGS,","HCG,")
    if stage=="rules":
        return source.replace("haidass_gate_sweep","haidass_consecutive_gate").replace(
            "T64 Haidass gate","T64 Haidass consecutive")
    if stage not in ("guest","host"):
        return source
    # Process three eight-row oracle blocks. Keep g2/g3 inputs identical to HGS.
    source=once(source,"static int input(unsigned p,unsigned c)\n{",
                "static unsigned input_offset;\nstatic int input(unsigned p,unsigned c)\n{\n    p+=input_offset;")
    layout=(HERE/"bindings.h").read_text()
    if stage=="host":
        source=once(source,"LOW=6962928-GUARD, HIGH=7511392+256+PITCH*3+GUARD",
                    "LOW=4287024, HIGH=7488240+4*PITCH")
        source=once(source,"int main(void)",
                    layout+"\nint main(void)")
        source=once(source,"if(!valid_sweep() || row_at(7)", "if(!check_plan() || row_at(7)")
        source=once(source,"if(!fixture(&g)||compare(&g,first_row))return 3;",
                    "for(unsigned b=0;b<GROUPS/2;b++){\n"
                    "            input_offset=block_offset[b];make_reference();\n"
                    "            if(!fixture(&g)||compare(&g,first_row))return 3;\n        }")
        return source.replace("words+=g.strips*32*ROWS;","words+=g.strips*32*POSITIONS;").replace(
            "words!=ROWS*OUTPUTS","words!=POSITIONS*OUTPUTS")
    prefix=source[:source.index("/* The original signed scalar oracle")]
    prefix=once(prefix,"PhysicalAddr(lease)>ROW0","PhysicalAddr(lease)>LOW")
    prefix=once(prefix,"vi>ROW0-320u","vi>LOW-320u")
    shared=part(source,"/* Same uncached","/* Common joint poll.")
    driver=once((HERE/"guest.c").read_text(),'#include "common.inc"',shared)
    return prefix+layout+driver


if __name__=="__main__":
    sys.stdout.write(render(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.169
