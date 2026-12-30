"""Standalone matched CPU and certified RSP b18 receipt fixtures."""
import re
import unittest

import plan_observation as observe
from test_plan_observation import sample, early_wire, signed_wire


def wire(active, tokens=(31928,21661,25,7)):
    text = signed_wire(early_wire(sample(tokens))).replace(
        "TBDS,SESSION_EDGE,", "TBDS,QUEUE,active=4,mask=15,peak=4\nTBDS,SESSION_EDGE,", 1)
    # Give prefill the same synthetic extra 200 Count ticks in both arms.
    text = text.replace("i=1,ticks=3000100,", "i=1,ticks=3000300,").replace(
        "i=1,op=4,wall=1,", "i=1,op=4,wall=201,")
    text = re.sub(r",total=(\d+)\nTBDS,STATE", lambda m: f",total={int(m[1])+200}\nTBDS,STATE",text)
    rows = []
    for layer, fan in re.findall(r"TBDS,WAVE,i=1,l=(\d+),.*?,fan=(\w+)",text):
        n = 1 if layer=="11" else 23
        attempt = int(active and n>1)
        counts = [int(x,36) for x in fan]
        encoded = []
        for t in range(n):
            rank = sorted(range(24), key=lambda e: -counts[e])[:4]
            code = (2 if t else 1) if attempt else 0
            for e in rank:
                assert counts[e]>0
                counts[e]-=1
                code = code*32+e
            encoded.append(f"{code:06x}")
        ok = attempt*(n-1)
        rows += [f"TBDS,RT,l={layer},mode={int(active)},n={n},pack={attempt},cert={attempt},"
                 f"rsp={2*attempt},rescore={attempt},cpu=1,accept={ok},reject={attempt},"
                 f"full={n-ok},loads={attempt},load_ticks={attempt},close={attempt}",
                 f"TBDS,RID,l={layer},ids={''.join(encoded)}"]
    return text.replace("TBDS,IDS,", "\n".join(rows)+"\nTBDS,IDS,")


class TestRouter(unittest.TestCase):
    def test_valid(self):
        for name,(pin,active) in observe.ROUTER_PREFILL.items():
            for ids in ((7,), (12,1), (12,9,7), (12,9,8,7), (12,9,8,6)):
                result = observe.validate(wire(active,ids),fixture=name,rom_zhash=pin)
                rows = result["router_prefill"]
                self.assertEqual(sum(r["n"] for r in rows),254)
                self.assertEqual(sum(r["accept"] for r in rows),active*242)
                self.assertEqual(rows[-1]["full"],1)

    def test_reject(self):
        name = "tinybrain-router-prefill-active"
        pin,_ = observe.ROUTER_PREFILL[name]
        text = wire(True)
        for bad in (wire(False),text.replace("load_ticks=1","load_ticks=3",1),
                    text.replace("accept=22","accept=23",1),text.replace("cpu=1,","cpu=201,",1),
                    re.sub(r"(RID,l=0,ids=)......",r"\g<1>100000",text),
                    re.sub(r"(RID,l=0,ids=)......",r"\g<1>1b5ab7",text),
                    text.replace("RID,l=0","RID,l=1",1),
                    text.replace("l=11,mode=1,n=1,pack=0","l=11,mode=1,n=1,pack=1")):
            with self.assertRaises(ValueError):
                observe.validate(bad,fixture=name,rom_zhash=pin)
        with self.assertRaises(ValueError):
            observe.validate(text,fixture="tinybrain-router-prefill-control",rom_zhash=pin)




class Guest(unittest.TestCase):
    def test_cpu_reorder_ties_and_rejection(self):
        """Control the proposed logits and confidence answer, use real CPU dots."""
        from pathlib import Path
        import subprocess
        import tempfile
        import joint_route_cpu
        import joint_router_v6 as guest
        from test_route_cpu import fragment
        source = guest.HERE.parent/"tinybrain/tinybrain.c"
        paired = joint_route_cpu.apply(source,source.read_text())
        parts = ["""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
enum { D=768, EXPERTS=24, SELECTED=4 };
struct token_state { float x[D]; struct { int ids[4]; float prob[4]; } ffn; };
static _Alignas(64) uint8_t buffer[24*D*4];
struct jrt_space { float scores[24], bounds[2][24]; };
static struct {struct jrt_space rt;} jrt_storage;
static struct {bool failed;} packed_sp;
static bool cert;
enum tb_pk_rt_result { TB_PK_RT_OK, TB_PK_RT_CPU, TB_PK_RT_ERROR };
static enum tb_pk_rt_result mock_result;
static bool tb_rt_confident(float b[2][24],float *s,int *ids,float fourth,uint32_t peak) {
    assert(ids[0]==9 && ids[1]==7 && ids[2]==3 && ids[3]==4 && fourth==1);
    assert(peak==123);
    return cert;
}
static unsigned jrt_now(void) {static unsigned ticks;return ++ticks;}
static bool jrt_idle(void) {return true;}
static void jrt_fault(void) {assert(0);}
#define jrt_scores(sp,w,x,peak,b) (*(peak)=123,mock_result)
""", (guest.HERE/"joint_router_types.inc").read_text()]
        parts.extend(fragment(paired,name) for name in
                     ("from_bits","route_weight_le","softmax","route"))
        code = (guest.HERE/"joint_router.inc").read_text()
        parts.extend(fragment(code,name) for name in ("jrt_rescore","jrt_route"))
        parts.append("""
int main(void) {
    struct token_state x={.x={1}}, expected=x;
    struct jrt_row row={0};
    float *s=jrt_storage.rt.scores;
    s[4]=4; s[9]=3; s[3]=2; s[7]=1;
    for(int e=0;e<24;++e) {
        float value=e==9 ? 3 : e==7 ? 2 : (e==3 || e==4);
        memcpy(buffer+e*D*4,&value,4);
    }
    route(&expected);
    cert=true;
    jrt_route(&row,&x,true);
    assert(row.accept==1 && row.full==0 && (row.ids[0]>>20)==2);
    assert(!memcmp(&x.ffn,&expected.ffn,sizeof x.ffn));
    float winner=5;
    memcpy(buffer,&winner,4);
    route(&expected);
    cert=false;
    jrt_route(&row,&x,true);
    assert(row.reject==1 && row.full==1 && (row.ids[1]>>20)==1);
    assert(x.ffn.ids[0]==0 && !memcmp(&x.ffn,&expected.ffn,sizeof x.ffn));
    mock_result=TB_PK_RT_CPU;
    jrt_route(&row,&x,true);
    assert(row.reject==1 && row.full==2 && (row.ids[2]>>20)==0);
    jrt_route(&row,&x,false);
    assert(row.full==3 && row.n==4);
}
""")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as work:
            exe = Path(work)/"route-test"
            subprocess.run(["cc","-O3","-std=c11","-fno-fast-math","-ffp-contract=off",
                            "-x","c","-","-lm","-o",exe], input="\n".join(parts),text=True,check=True)
            subprocess.run([exe],check=True)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
