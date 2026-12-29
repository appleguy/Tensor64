"""Compare exact FP32 outputs, top-four ties and reads on the native CPU path."""
from pathlib import Path
import json
import re
import subprocess
import tempfile
import unittest

import joint_route_cpu
import planner_build


def fragment(source, name):
    start = re.search(r"^static [^\n]*\b" + name + r"\(", source, re.M).start()
    return source[start:source.index("\n}", start) + 2]


class Router(unittest.TestCase):
    def test_only_changes_router(self):
        path = planner_build.DEFAULT
        original, flags = planner_build.options(path)
        doc = dict(json.loads(path.read_text()), route_cpu='paired')
        summary, selected = planner_build.options(path, config=doc)
        self.assertEqual(summary, dict(original, route_cpu='paired'))
        idx = selected.index('--route-cpu')
        self.assertEqual(selected[idx+1], 'paired')
        self.assertEqual(selected[:idx] + selected[idx+2:], flags)
        with self.assertRaises(ValueError):
            planner_build.options(path, config=dict(doc, route_cpu='missing'))

    def test_dot_and_selection(self):
        source = planner_build.CORE / "tinybrain.c"
        body = source.read_text()
        paired = joint_route_cpu.apply(source, body)
        parts = ["""
#include <assert.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
enum { D=768, EXPERTS=24, SELECTED=4 };
struct token_state { float x[D]; struct { int ids[SELECTED]; float prob[SELECTED]; } ffn; };
static _Alignas(64) uint8_t buffer[EXPERTS*D*4];
static float raw[EXPERTS];
""" ]
        parts.extend(fragment(body, name) for name in ('u32', 'from_bits', 'softmax'))
        load = fragment(paired, 'route_weight_le')
        # Model the value of a word in a big-endian register, using the
        # original file bytes even when the host itself is little-endian.
        word = 'memcpy(&word, __builtin_assume_aligned(p, 4), sizeof(word));'
        self.assertIn(word, load)
        for name, text in (('stock',body), ('pair',paired), ('big',paired)):
            if name == 'pair':
                parts.append(load)
            if name == 'big':
                model = load.replace(word, 'word=(uint32_t)p[0]<<24 | (uint32_t)p[1]<<16 | (uint32_t)p[2]<<8 | p[3];')
                parts.append('#undef __BYTE_ORDER__\n#define __BYTE_ORDER__ __ORDER_BIG_ENDIAN__\n' +
                             model.replace('route_weight_le', 'big_weight'))
            route = fragment(text, 'route').replace('void route(', 'void '+name+'(')
            if name == 'big':
                route = route.replace('route_weight_le', 'big_weight')
            self.assertIn('/* Softmax', route)
            parts.append(route.replace('/* Softmax', 'memcpy(raw,weights,sizeof raw); /* Softmax'))
        parts.append("""
static float value(void) {
    static uint32_t state=4321;
    state=1664525u*state+1013904223u;
    return ((int)(state>>8)-8388608)*0x1p-23f;
}
int main(void) {
    for (int t=0; t<64; t++) {
        struct token_state a={0};
        for (int i=0;i<D;i++) a.x[i]=value();
        if (t) for (unsigned i=0;i<sizeof buffer;i+=4) {
            float f=value();
            uint32_t word;
            memcpy(&word,&f,4);
            for (int j=0;j<4;j++) buffer[i+j]=(uint8_t)(word>>(8*j));
        }
        struct token_state b=a,c=a;
        float reference[EXPERTS];
        stock(&a);
        if (!t) for(int i=0;i<SELECTED;i++) assert(a.ffn.ids[i]==i);
        memcpy(reference,raw,sizeof raw);
        pair(&b);
        assert(!memcmp(reference,raw,sizeof raw) && !memcmp(&a.ffn,&b.ffn,sizeof a.ffn));
        big(&c);
        assert(!memcmp(reference,raw,sizeof raw) && !memcmp(&a.ffn,&c.ffn,sizeof a.ffn));
    }
}
""")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            output = Path(folder) / 'test-route'
            subprocess.run(['cc','-O3','-std=c11','-fno-fast-math','-ffp-contract=off',
                            '-x','c','-','-lm','-o',output], input='\n'.join(parts), text=True, check=True)
            subprocess.run([output], check=True)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
