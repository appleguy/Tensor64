"""Same trace and RSP head, plus live Q/K/V/O and selected expert down."""
import sys
import build
from projection_build import configure, projection, edit


def all_variant(unit,data):
    data=projection(unit,data)
    if unit.name=="native.c":
        data=edit(data,"(owner==5 && bytes==PACKET) ||","""(owner==5 && bytes==PACKET) ||
           (owner==3 && (bytes==PACKET || bytes==52224)) ||
           (owner==7 && (bytes==18944 || bytes==27136)) ||""")
        data=edit(data,"if (input->format!=TB_PK_Q4", """if (owner==3 || owner==7)
        return __real_tb_pk_project(sp,input,data,bytes,rows,out);
    if (input->format!=TB_PK_Q4""")
        data=edit(data,"++current.drains;","if (owner==5) ++current.drains;")
        data=edit(data,"static activity current,snap[4];","static activity current,snap[4];\nstatic unsigned owner;")
        data=edit(data,"current.reads+extra[3][0]",
                  "current.reads+extra[3][0]+extra[3][3]+extra[3][4]+extra[3][6]")
        return (data.replace("TBMH,","TBMA,").replace('"TBMH"','"TBMA"')
                .replace('"tbmh28"','"tbma28"')
                .replace('"tinybrain_staged_mixed_head"','"tinybrain_staged_mixed_all"'))
    if unit.name!="tinybrain.c":
        return data
    code=(build.HERE/"all_projection.inc").read_text()
    data=edit(data,"static int attention_rows(",code+"\nstatic int attention_rows(")
    start=data.index("if (first < count && project_as(l->q")
    stop=data.index("for (int i = 0; i < first; ++i) append_attention",start)
    data=data[:start]+"""if (project_matrix(layer,V8_ATTN_Q,0,jobs,count,first)) return -1;
    for (int i=0;i<count;i++) jobs[i].out=tile[i].attn.k;
    if (project_matrix(layer,V8_ATTN_K,0,jobs,count,0)) return -1;
    for (int i=0;i<count;i++) jobs[i].out=tile[i].attn.v;
    if (project_matrix(layer,V8_ATTN_V,0,jobs,count,0)) return -1;
    """+data[stop:]
    data=edit(data,"project_as(l->o, D, D, jobs+first, count-first, BODY_TYPE)",
              "project_matrix(layer,V8_ATTN_O,0,jobs,count,first)")
    start=data.index("int down = down_type(",data.index("static bool exec_down("))
    data=data[:start]+data[data.index("for (unsigned j",start):]
    start=data.index("#ifdef TB_V8",data.index("static bool exec_down("))
    stop=data.index("tbmt_switch(GATE); return ok;",start)
    return data[:start]+"""    }
    tbmt_switch(DOWN);
    bool ok = !project_matrix((unsigned)(l-layers),V8_DOWN,batch->expert,jobs,batch->count,0);
    """+data[stop:]


if __name__=="__main__":
    configure("all")
    {"build":lambda:build.build(mixed=True,adapt=all_variant),
     "ares":lambda:build.ares("TBMA")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
