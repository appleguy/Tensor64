"""Select the signed HALF down kernel from the plan, keeping both paths linked."""
from pathlib import Path
from runpy import run_path

from resident_frequency_build import edit


def apply(unit, data, *, binding):
    if (binding.strip_backing != "scheduled" or binding.q4s_backing != "qw" or
            binding.pages[7] not in ("q6", "strip") or "strip" in binding.pages[:7]):
        raise ValueError("Q6D pair requires Q4W and scheduled strip only for HALF down")
    if unit.name == "packed_kernels.c":
        kernel = Path(__file__).resolve().parents[1] / "tinybrain_packed_kernels/q6_down.py"
        return run_path(str(kernel))["consumer"](data, binding)
    if unit.name != "native.c":
        return data
    # Force identical dispatch even when the compiler knows all eight page IDs.
    data = edit(data, "static const uint8_t jip_page[]", """extern bool tb_pk_project_q6_down(struct tb_pk_sp *,const struct tb_pk_input *,
                                  const void *,size_t,unsigned,float *);
static const volatile uint8_t jip_page[]""")
    data = edit(data, "page==2u ? input->format!=TB_PK_Q6_HALF",
                "(page==2u || page==3u) ? input->format!=TB_PK_Q6_HALF")
    data = edit(data, "    bool ok=page==8u ?", """    if ((page==3u && role!=7u) ||
        (role==7u && ((page!=2u && page!=3u) || bytes!=26880u)))
        v8c_retain(&controller,234);
    bool ok=page==3u ? tb_pk_project_q6_down(sp,input,packet,bytes,rows,out) :
            page==8u ?""")
    return data


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
