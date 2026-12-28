"""Small synthetic checks for the matched arithmetic observer."""
import unittest
import json
import subprocess
import struct
import sys

import numpy as np
from v6_packet_parity import HERE,aggregate,build,compare,decision,saved_differences,unpack
from v6_packet_parity_free import alignment,check,decode,describe
from v6_packet_parity_bytes import render
from v6_packet_parity_body import body_reader,first_routes,packet_encoder


def fixture():
    rows=np.arange(4,dtype="<i4").reshape(1,1,4)
    logits=np.array([[2.,2.,1.,0.],[1.,2.,3.,4.]],dtype="<f4")
    return dict(valid=np.ones((2,12),bool),routes=np.tile(rows,(2,12,1)),
                attention=np.zeros((2,12,768),"<f4"),cache=np.zeros((12,4,2,2,64),"<u2"),
                logits=np.repeat(logits[:,None,:],4,axis=1),
                down=np.array([1,0,0,0,0,0],"<f8"),checks=np.zeros(3,"<u8"))


class Parity(unittest.TestCase):
    def test_pinned_hooks_keep_last_query(self):
        text=build()
        self.assertEqual(text.count("y = observed_q6("),1)
        self.assertNotIn("#define TB_ROUTE ",text)
        self.assertIn("route_base = position + first;",text)
        self.assertIn("t64_q6_scale_add(sum,dot,scale",text)
        self.assertIn("tb_v8_dot_q6(row,in,cols)",text)

    def test_fixed_top1_and_tie(self):
        a=fixture()["logits"][:,0]
        b=a.copy()
        b[1,2]=5
        b[0,3]=-0.
        result=decision(a,b)
        self.assertEqual((result["top1"],result["bits"],result["first_changed"]),(1,2,1))
        self.assertEqual(result["prefill_top1"],0)
        self.assertIsNone(decision(a,a)["first_changed"])

    def test_separate_changes_and_rerank(self):
        a,b=fixture(),fixture()
        b["routes"][0,2]=[1,0,2,3]
        b["routes"][1,7]=[1,2,3,4]
        b["cache"][1,3,1,0,2]=1
        b["attention"][1,2,10]=-0.
        b["logits"][0,2,1]=4
        b["logits"][1,2,:]=[4,3,2,1]
        stats=compare(a,b)
        self.assertEqual(stats["routes"]["ordered"],2)
        self.assertEqual(stats["routes"]["sets"],1)
        self.assertEqual(stats["attention"]["bits"],1)
        self.assertEqual((stats["kv"]["k"],stats["kv"]["v"]),(0,1))
        self.assertEqual(stats["vs_reference"]["packet"]["top1"],2)
        self.assertEqual(stats["rerank"][2]["vs_reference"],1)
        self.assertEqual(stats["rerank"][4]["vs_reference"],0)

    def test_short_or_wrong_probe(self):
        with self.assertRaises(ValueError):
            unpack(b"",1,1)
        with self.assertRaises(ValueError):
            unpack(bytes(1048576),1,1)

    def test_saved_replay_and_aggregation(self):
        a=fixture()
        tape=np.array(a["routes"],copy=True)
        tape[1,3]=[1,0,2,3]
        tape[0,8]=[5,3,2,1]
        metrics=saved_differences(a,1,[0,3],tape)
        self.assertEqual(metrics,dict(layers=24,ordered=2,sets=1,top1_fp=0,top1_packet=0))
        with self.assertRaises(ValueError):
            saved_differences(a,2,[0,3],tape)
        row=compare(a,a)
        row["vs_saved"]=metrics
        modes=("fp","packet","two_pass","rounded_fp","order_only")
        states=dict(steps=2,**dict.fromkeys(modes,row))
        cases=json.loads(json.dumps(dict(sky=states,mirror=states,broad_0=states)))
        out=aggregate(cases)
        self.assertEqual(out["short"]["packet"]["vs_saved"]["ordered"],4)
        self.assertEqual(out["broad"]["steps"],2)
        self.assertEqual(out["broad"]["packet"]["rerank"]["2"],0)


class Free(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(HERE.parents[2]))
        cls.addClassCleanup(sys.path.pop,0)

    @staticmethod
    def response(prompt,words):
        initial=bytes(4*32000+len(prompt)*12*2*256*2)
        rows=bytearray(initial)
        for i,(token,piece) in enumerate(words):
            rows+=struct.pack("<ii",token,len(piece))+piece
            rows+=struct.pack("<4i",3,1,2,0)*(12 if i else 12*len(prompt))
        return initial,rows

    def test_no_reasoning_suppression_or_line_stop(self):
        prompt=(3,6)
        words=[(13,b"<think>"),(22,b"\n"),(14,b"</think>"),(88,b"\n"),(7,b"")]
        ordinary,data=self.response(prompt,words)
        output=decode("r",prompt,ordinary,data)
        self.assertEqual(output[0],dict(id="r",prompt=2,generated=5,reason="eos",reasoning=3,header=0))
        self.assertEqual(describe([output])["decode"],4)
        _,arms=check([output],{"r":prompt})
        self.assertEqual(arms["r"][0].n_input,2)
        self.assertEqual(alignment(arms,arms)["identical"],1)
        changed=decode("r",prompt,*self.response(prompt,[(13,b"<think>"),(1,b"")]))
        self.assertEqual(changed[0]["reasoning"],1)
        _,second=check([changed],{"r":prompt})
        result=alignment(arms,second)
        self.assertEqual((result["matched_positions"],result["matched_decision_layers"]),(2,24))
        self.assertEqual(result["changed_first"],0)

    def test_cap_and_first_decision(self):
        prompt=[3]*127
        initial,raw=self.response(prompt,[(13,b"<think>")])
        output=decode("r",prompt,initial,raw)
        self.assertEqual(output[0]["reason"],"cap")
        self.assertEqual(output[0]["reasoning"],1)
        self.assertEqual(describe([output])["decode"],0)
        check([output],{"r":prompt})
        with self.assertRaises(ValueError):
            decode("r",prompt,initial,raw+b"\0")
        raw[8]=1
        with self.assertRaises(ValueError):
            decode("r",prompt,initial,raw)

    def test_full_prefill_observer(self):
        self.assertIn("#define TB_ALL_PROMPT_ROWS",build(free=True,full=True))
        self.assertNotIn("#define TB_ALL_PROMPT_ROWS",build(free=True))

    def test_saved_token_boundaries(self):
        prompts={"r":(2,3)}
        ids={"r":(13,21,14,4,7)}
        pieces={13:b"<think>",21:b"\x00",14:b"</think>",4:b"\n",7:b""}
        lengths=[dict(id="r",prompt=2,generated=5,reasoning=3,reason="eos")]
        text=render(prompts,ids,pieces,lengths)
        self.assertIn("OUT\tr\t13,21,14,4,7\t",text)
        self.assertTrue(text.endswith("BYTES\tr\t7\t1\t8\t1\t0\n"))
        with self.assertRaises(ValueError):
            render(prompts,ids,{**pieces,7:b"stop"},lengths)

    def test_body_slot_and_order(self):
        prog=body_reader(build(free=True))
        subprocess.run(["cc","-std=c11","-x","c","-fsyntax-only","-"],input=prog,text=True,check=True)
        self.assertIn("body_checks!=3*LAYERS",prog)
        self.assertIn("if (type == Q4_K && !jobs[0].packed)",prog)
        self.assertIn("q.d[s]*(pos - neg)",prog)
        self.assertIn("return from_half(bits)",prog)
        self.assertNotIn("y = tb_v8_dot_q4(row, jobs[t].in, cols);",prog)
        # One complete synthetic 64-row band via the shared encoder.
        namespace={}
        exec(packet_encoder(),namespace)
        data=namespace["encode_band"]("gate4",bytes((108,3,0,4)+140*(0,))*192)
        self.assertEqual(len(data),28416)
        self.assertEqual(data[1152:1154],b"\x03\x6c")
        self.assertEqual(data[-2:],b"\x04\x00")

    def test_stage_first_and_divergence_cut(self):
        prompt=(2,3,4)
        ordinary,raw=self.response(prompt,[(8,b"a"),(9,b"b"),(7,b"")])
        left=decode("r",prompt,ordinary,raw)
        cursor=len(ordinary)
        data=bytearray(raw)
        # Prefill runs layer-major within a block. A difference on row 1,
        # layer 0 is encountered before one on row 0, layer 4.
        for off in (4,11,12,24+3):
            struct.pack_into("<4i",data,cursor+9+off*16,1,3,2,5)
        cursor+=9+36*16
        struct.pack_into("<i",data,cursor,12)
        struct.pack_into("<4i",data,cursor+9,1,3,2,0)
        # Ignore this row after winners diverge.
        struct.pack_into("<4i",data,cursor+9+12*16+8,1,3,2,6)
        right=decode("r",prompt,ordinary,data)
        x,a=check([left],{"r":prompt})
        y,b=check([right],{"r":prompt})
        totals,records=first_routes(x,y,a,b)
        self.assertEqual(records["r"]["prefill"]["sets"],[1,0])
        self.assertEqual(records["r"]["omitted"]["sets"],[0,11])
        self.assertEqual(records["r"]["first"]["sets"],[0,3])
        self.assertEqual(records["r"]["decode"]["ordered"],[1,0])
        self.assertIsNone(records["r"]["decode"]["sets"])
        self.assertEqual(totals["decode"]["layers"],12)
        self.assertEqual(records["r"]["first_changed_prediction"],1)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
