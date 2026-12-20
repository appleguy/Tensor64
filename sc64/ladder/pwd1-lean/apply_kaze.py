# Kaze #1: create-dirty-exclusive on the attention weight rows p->a (fully overwritten each call, 512 B)
import sys
p=sys.argv[1]+"/benchmarks/n64/l1_decoder/attention.h"; s=open(p).read()
a="    for (unsigned r=0;r<2;r++) {\n        float mx=-INFINITY;\n        float f=p->qs[r]*0.125f;"
assert a in s
b="""    { uintptr_t cb_=((uintptr_t)p->a+15)&~(uintptr_t)15, ce_=((uintptr_t)p->a+sizeof(p->a))&~(uintptr_t)15;
      for (; cb_<ce_; cb_+=16) __asm__ volatile("cache 0x0d, 0(%0)"::"r"(cb_):"memory"); }
"""
s=s.replace(a,b+a,1); open(p,"w").write(s); print("kaze1 applied")
