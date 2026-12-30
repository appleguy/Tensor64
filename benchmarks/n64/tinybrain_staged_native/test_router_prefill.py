"""Standalone matched CPU and certified RSP b18 receipt fixtures."""
import re
import unittest

import plan_observation as observe
from test_plan_observation import sample, early_wire, signed_wire


def _b10(text):
    from mixed_issue_receipt import _program
    waves = []
    def extend(m):
        layer = int(m[2])
        fan = [int(x,36) for x in m[3]]
        if layer < 11:
            for expert in sorted(range(24), key=lambda e: -fan[e])[:4]:
                fan[expert] += 2
        waves.append(dict(layer=layer,fanout=fan))
        return m[1] + "".join("0123456789abcdefghijklmnopqrstuvwxyz"[n] for n in fan)
    text = re.sub(r"(TBDS,WAVE,i=1,l=(\d+),.*?,fan=)(\w+)",extend,text)
    text = text.replace("setup=101,", "".join(f"t{i}=0," for i in range(4,12))+"setup=101,")
    text = text.replace("prompt=23,", "prompt=25,").replace("projects=16256","projects=17664")
    text = text.replace("djobs=12192","djobs=13248").replace("ajobs=8304","ajobs=9024")
    counts, drains, digest = _program(waves, True, prompt=25, q6_down=True)
    for page,(loads,reuse) in counts.items():
        tag = f"TBDS,IMEM,i=1,id={page},"
        text = re.sub(tag+".*",tag+f"load={loads},reuse={reuse},ticks={loads}",text)
    return re.sub("TBDS,IMEM_END,i=1,.*", f"TBDS,IMEM_END,i=1,drain={drains},hash={digest}",text)


def choice_wire(name, tokens=(7,)):
    _,(prompt,),mask,dense,expert = observe.ROUTER_CHOICE[name]
    return wire(None, tokens, prompt=prompt, mask=mask).replace(
        "sd=896,early=768,", f"sd=896,early={32*expert},").replace(
        "sd=692,early=581,", f"sd=692,early={dense},")


def wire(active, tokens=(31928,21661,25,7), *, prompt=23, mask=None):
    text = signed_wire(early_wire(sample(tokens))).replace(
        "TBDS,SESSION_EDGE,", "TBDS,QUEUE,active=4,mask=15,peak=4\nTBDS,SESSION_EDGE,", 1)
    if prompt==25:
        text = _b10(text)
    # Give prefill the same synthetic extra 200 Count ticks in both arms.
    text = text.replace("i=1,ticks=3000100,", "i=1,ticks=3000300,").replace(
        "i=1,op=4,wall=1,", "i=1,op=4,wall=201,")
    text = re.sub(r",total=(\d+)\nTBDS,STATE", lambda m: f",total={int(m[1])+200}\nTBDS,STATE",text)
    rows = []
    for layer, fan in re.findall(r"TBDS,WAVE,i=1,l=(\d+),.*?,fan=(\w+)",text):
        n = 1 if layer=="11" else prompt
        if mask is not None:
            active = (mask >> int(layer)) & 1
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


def prep_wire(name, tokens=(7,)):
    """Combined AP, selected router and four-credit split wire."""
    mode = observe.ROUTER_PREP[name][1]
    text = choice_wire("tinybrain-router-choice-fold-selected", tokens)
    if mode:
        text = text.replace("sd=692,early=641,", "sd=692,early=618,")
    rows = []
    for i in range(1, len(tokens)+1):
        q, v, o = (276,276,254) if i == 1 else (12,12,12)
        joined = q+v+o
        loads = mode*(joined-int(i==1))
        mask = mode*4095
        omask = mode*2047 if i == 1 else mask
        rows.append(f"TBDS,AP,i={i},mode={mode},q={q},v={v},o={o},tq=1,tv=1,to=1,"
                    f"loads={loads},rep=0,max=0,joined={joined},mq={mask},mv={mask},mo={omask}")
        for key in (f"PHASE,i={i},ticks=", f"OP,i={i},op=3,wall="):
            text = re.sub(key+r"(\d+)", lambda m: key+str(int(m[1])+3), text)
    text = re.sub(r",total=(\d+)\nTBDS,STATE",
                  lambda m: f",total={int(m[1])+3*len(rows)}\nTBDS,STATE", text)
    return text.replace("TBDS,IDS,", "\n".join(rows)+"\nTBDS,IDS,")


class TestRouter(unittest.TestCase):
    def test_packed_gate_modes(self):
        for _, mode in observe.GATE_PREP.values():
            for steps in range(4):
                wire = [f"TBDS,GPREP,i={i},mode={mode},rows={n},shadow={n if mode == 0 else 0},"
                        f"loads={n if mode == 2 else 0},joined={n},ticks=123"
                        for i, n in enumerate([254]+[12]*steps, 1)]
                clean, records = observe._gate_rows(wire+["TBDS,DPREP,"], mode)
                self.assertEqual(clean, ["TBDS,DPREP,"])
                self.assertEqual(len(records), 1+steps)
                for field in ("mode", "rows", "shadow", "loads", "joined", "ticks"):
                    with self.assertRaises(ValueError):
                        observe._gate_rows([re.sub(field+r"=\d+", field+"=0" if field == "ticks"
                                                  else field+"=255", wire[0]), *wire[1:], *clean], mode)

    def test_b10_view_wire(self):
        for name, (pin, direct) in observe.B10_VIEW.items():
            early = choice_wire("tinybrain-router-choice-b10-auto")
            if name == observe.B10_PRIOR33:
                with self.assertRaisesRegex(ValueError, "layout differs"):
                    observe.validate(early, fixture=name, rom_zhash=pin)
            else:
                result = observe.validate(early, fixture=name, rom_zhash=pin)
                self.assertEqual(result["router_view"], [])
                self.assertNotIn("attention_prep", result)
            phases = [f"TBDS,PHASE,i={i},ticks=10,calls=2086,sectors=133943,"
                      f"copies={50-24*direct},bytes={962166-884736*direct}" for i in range(2,13)]
            rows = [f"TBDS,RVIEW,i={i},l={l},direct={direct},ids=1091,row21=1065353216"
                    for i in range(2,13) for l in range(12)]
            lines = [*phases, "TBDS,RID,l=11,ids=000443", *rows,
                     "TBDS,IDS,", "TBDS,STATE,", "TBDS,END,prompt=25,steps=11,"]
            clean, parsed = observe._native_views(lines, direct, b10=True)
            self.assertEqual(len(parsed), 132)
            self.assertEqual(parsed[-1]["i"], 12)
            self.assertTrue(all(s.endswith("copies=50,bytes=962166") for s in clean[:11]))
            for bad in (lines[:-4]+lines[-3:], lines[:-1]+["TBDS,END,prompt=25,steps=12,"],
                        phases+["TBDS,AP,"]+lines[12:], [lines[0]+"0"]+lines[1:]):
                with self.assertRaises(ValueError):
                    observe._native_views(bad, direct, b10=True)

    def test_b18_slot_pair(self):
        wire = prep_wire("tinybrain-router-prep-selected")
        pairs = (("tinybrain-router-b18-jv000", "tinybrain-router-b18-clear"),
                 ("tinybrain-router-b18-conflict", "tinybrain-router-b18-clear"),
                 ("tinybrain-router-b18-early800", "tinybrain-router-b18-clear"),
                 ("tinybrain-router-b18-rh048", "tinybrain-router-b18-rh108"),
                 ("tinybrain-router-b18-rh048", "tinybrain-router-b18-clear"),
                 ("tinybrain-router-b18-rh108", "tinybrain-router-b18-clear"),
                 ("tinybrain-router-b18-empty540", "tinybrain-router-b18-clear"),
                 ("tinybrain-router-b18-loop440", "tinybrain-router-b18-hold460"),
                 ("tinybrain-router-b18-loop440", "tinybrain-router-b18-loop340"),
                 ("tinybrain-router-b18-loop340", "tinybrain-router-b18-hold460"))
        for name, other in (*pairs, *(pair[::-1] for pair in pairs)):
            pin, mode = observe.ROUTER_VIEW[name]
            self.assertEqual(mode, 1)
            result = observe.validate(wire, fixture=name, rom_zhash=pin)
            self.assertEqual(result["router_view"], [])
            self.assertEqual(result["attention_prep"][0]["loads"], 805)
            with self.assertRaisesRegex(ValueError, "native view link mismatch"):
                observe.validate(wire, fixture=other, rom_zhash=pin)

    def test_b18_dense_issue_controls(self):
        from joint_ring_receipt import _validate
        from test_joint_ring_receipt import pi_sample
        early = pi_sample(active=True)
        for name, (pin, active, offset) in observe.B18_DENSE.items():
            result = observe.validate(prep_wire("tinybrain-router-prep-selected"),
                                      fixture=name, rom_zhash=pin)
            self.assertEqual(result["offset"], offset)
            def decode(raw):
                return _validate(raw, True, "TBR1", "54425250", True, True, dense_early=active)
            serial = early.replace("overlap=307,", "overlap=0,").replace("overlap=336,", "overlap=0,")
            for phase in decode(early if active else serial)["phases"][2:]:
                self.assertEqual(phase["joint"]["slot1"], 154)
                self.assertEqual(phase["atpi"]["slot1"], 192)
            for n in (307, 336):
                with self.assertRaises(ValueError):
                    decode(early.replace(f"overlap={n},", "overlap=0,"))

    def test_native_view_witness(self):
        for _, mode in observe.ROUTER_VIEW.values():
            header = f"TBDS,PHASE,i=2,ticks=10,calls=2086,sectors=133943,copies={50-24*mode},bytes={962166-884736*mode}"
            rows = [f"TBDS,RVIEW,i=2,l={l},direct={mode},ids=1091,row21=0" for l in range(12)]
            lines = [header, "TBDS,AP,", *rows, "TBDS,IDS,", "TBDS,STATE,", "TBDS,END,prompt=23,steps=1,"]
            clean, view = observe._native_views(lines, mode)
            self.assertEqual(view[0]["ids"], [0, 1, 2, 3])
            self.assertEqual(len(view), 12)
            self.assertEqual(len(clean), 5)
            for bad in (lines[:2]+lines[3:], lines[:2]+rows[::-1]+lines[-3:],
                        [header.replace("copies=", "copies=1")]+lines[1:],
                        [x.replace("ids=1091", "ids=0") for x in lines]):
                with self.assertRaises(ValueError):
                    observe._native_views(bad, mode)
            with self.assertRaises(ValueError):
                observe._native_views(lines, 1-mode)

    def test_combined_prep(self):
        for name, (pin, mode) in observe.ROUTER_PREP.items():
            def read(raw):
                return observe.validate(raw, fixture=name, rom_zhash=pin)
            for ids in ((7,), (12,1), (12,9,7), (12,9,8,7), (12,9,8,6)):
                text = prep_wire(name,ids)
                result = read(text)
                self.assertEqual(len(result["router_prefill"]),12)
                self.assertEqual([r["loads"] for r in result["attention_prep"]],
                                 [805*mode]+[36*mode]*(len(ids)-1))
            for bad in (text.replace("tq=1,", "tq=2,", 1),
                        text.replace(f"mo={2047*mode}", "mo=4095", 1),
                        text.replace(f"loads={805*mode},rep", "loads=806,rep", 1),
                        text.replace("sd=692,early=", "sd=692,early=1", 1),
                        text.replace("TBDS,AP,i=1", "TBDS,AP,i=2", 1),
                        text.replace("RT,l=3,mode=1", "RT,l=3,mode=0", 1)):
                with self.assertRaises(ValueError):
                    read(bad)

    def test_two_tiles(self):
        from joint_router_v6 import specialize, HERE
        inputs = [(HERE/f"joint_router{suffix}.inc").read_text()
                  for suffix in ("_types","_report","")]
        for tiles in ((16,17),(32,1)):
            types, report, code, begin = specialize(*inputs,tiles)
            self.assertIn(f"ids[{max(tiles)}]",types)
            self.assertIn("jrt_rows[23]",code)
            self.assertIn(f"position=={tiles[0]} ",begin)
            self.assertIn(f"ids[{max(tiles)}*6+1]",report)
            # Each tile routes layers 0..10. Only the predicting tile routes 11.
            lines = ["TBDS,XPI,"]
            for k,n in enumerate([tiles[0]]*11+[tiles[1]]*11+[1]):
                l = k if k<11 else k-11
                lines.extend([f"TBDS,RT,l={l},mode=0,n={n},pack=0,cert=0,rsp=0,rescore=0,"
                              f"cpu=1,accept=0,reject=0,full={n},loads=0,load_ticks=0,close=0",
                              f"TBDS,RID,l={l},ids=" + "000443"*n])
            lines.append("TBDS,IDS,")
            rows = observe._router_rows(lines,0,tiles)
            self.assertEqual([(r["tile"],r["l"]) for r in rows],
                             [(0,l) for l in range(11)]+[(1,l) for l in range(12)])

    def test_selected(self):
        for name,(pin,(n,),mask,_,_) in observe.ROUTER_CHOICE.items():
            for tokens in ((7,), (12,1), (12,9,7)):
                text = choice_wire(name,tokens)
                rows = observe.validate(text,fixture=name,rom_zhash=pin)["router_prefill"]
                self.assertEqual([len(r["ids"]) for r in rows],[n]*11+[1])
                self.assertEqual(sum(r["attempted"]<<r["l"] for r in rows),mask)
                bad = text.replace("RT,l=3,mode="+str(mask>>3&1),"RT,l=3,mode="+str(1^(mask>>3&1)))
                with self.assertRaises(ValueError):
                    observe.validate(bad,fixture=name,rom_zhash=pin)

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
