"""TBJ2 offline integration. Image C asynchronous OFF hazard remains open."""
import re
import subprocess
import build
from route_build import route_variant, edit, run


def pinned(name):
    ref="a1b66bb750db3bb2742445a818dc91a27aa8b1d9"
    data=subprocess.check_output(["git","show",ref+":benchmarks/n64/tinybrain/"+name],
                                 cwd=build.HERE,text=True)
    return re.sub(r'^#include "[^"]+"$',"",data,flags=re.M)


def group(unit,data):
    data=route_variant(unit,data)
    if unit.name=="tinybrain.c":
        i=data.index("static bool exec_read(")
        j=data.index("static bool exec_project(",i)
        data=data[:i]+"""extern bool tbj_get(unsigned,const struct v8x_batch *,const struct v8x_op *,
           const void **,bool (*)(void *,unsigned,enum v8a_role,unsigned,unsigned,struct v8a_band *));
extern bool tbj_drop(const struct v8x_op *);
extern bool tbj_end(void);
static bool exec_read(void *ctx,const struct v8x_batch *batch,const struct v8x_op *op,const void **payload) {
    return tbj_get((unsigned)((const struct layer *)ctx-layers),batch,op,payload,exec_lookup);
}
"""+data[j:]
        data=edit(data,"(void)ctx; (void)op; return true;", "(void)ctx; return tbj_drop(op);")
        data=edit(data,"(void)batch; return tb_pk_drain(&packed_sp);",
                  "(void)batch; return tb_pk_drain(&packed_sp) && tbj_end();")
        return edit(data,"if (rc == V8X_OK) {",'if (rc != V8X_OK) return fail("group binding");\n        if (rc == V8X_OK) {')
    if unit.name!="native.c":
        return data
    body="\n".join(pinned(f) for f in ("v8_image_c_list.h","v8_grouped_gate.h","v8_grouped_gate.c"))
    body+="\n"+(build.HERE/"group.inc").read_text()
    data=edit(data,"static void sample(unsigned i)",body+"\nstatic void sample(unsigned i)")
    data=edit(data,"tbmr_sample(extra[i]);","tbmr_sample(extra[i]); list_sample(i);")
    data=edit(data,"report_ops(i);","list_report(i); report_ops(i);")
    data=edit(data,"if (v8_image_c_finish(&controller)",
              "if (session.active && !tbj_end() && !bad) bad=11;\n    if (v8_image_c_finish(&controller)")
    data=edit(data,"current.calls!=24","total.lists!=current.batches || current.calls!=24")
    return (data.replace("TBJR,","TBJ2,").replace('"TBJR"','"TBJ2"')
            .replace('"tbjr28"','"tbj228"')
            .replace('"tinybrain_staged_route"','"tinybrain_staged_group"'))


if __name__=="__main__":
    run("group","TBJ2",group)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
