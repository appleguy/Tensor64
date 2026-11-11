from pathlib import Path
p=Path("main.c");s=p.read_text()
anchor="#ifndef LIFE_FAST_INTERP\n#define LIFE_FAST_INTERP 0\n#endif"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+"""
#ifndef LIFE_SKIP_DEAD_QUANT
#define LIFE_SKIP_DEAD_QUANT 0
#endif
""")
a="""        int16_t input[LIFE_IN];
        for(int j=0;j<LIFE_IN;j++) {
            float v=feat[j]*life_scale[j]*128.f;
            if(v>32767.f)v=32767.f;
            if(v< -32768.f)v=-32768.f;
            input[j]=(int16_t)v;
        }
        if(((i+life_steps)%LIFE_NEURAL_STRIDE)==0) {
        for(int h=0;h<LIFE_H;h++) {"""
assert s.count(a)==1
b="""#if LIFE_SKIP_DEAD_QUANT
        /* The scalar Gray-Scott teacher still needs feat[] every cell,
           but INT8 quantization is only needed on neural-subset cells.
           Both kernels consume identical inputs on selected cells. */
        const bool neural_cell=((i+life_steps)%LIFE_NEURAL_STRIDE)==0;
        if(neural_cell){
#endif
        int16_t input[LIFE_IN];
        for(int j=0;j<LIFE_IN;j++) {
            float v=feat[j]*life_scale[j]*128.f;
            if(v>32767.f)v=32767.f;
            if(v< -32768.f)v=-32768.f;
            input[j]=(int16_t)v;
        }
#if LIFE_SKIP_DEAD_QUANT
        } /* non-neural cells don't quantize */
        if(neural_cell){
#else
        if(((i+life_steps)%LIFE_NEURAL_STRIDE)==0) {
#endif
        for(int h=0;h<LIFE_H;h++) {"""
s=s.replace(a,b)
a="""                         (((i+life_steps)%LIFE_NEURAL_STRIDE)==0?(1.f-mix):1.f)*exact[c]);"""
assert s.count(a)==1
s=s.replace(a,"""#if LIFE_SKIP_DEAD_QUANT
                         (neural_cell?(1.f-mix):1.f)*exact[c]);
#else
                         (((i+life_steps)%LIFE_NEURAL_STRIDE)==0?(1.f-mix):1.f)*exact[c]);
#endif""")
p.write_text(s)
p=Path("Makefile");s=p.read_text()
anchor="LIFE_FAST_INTERP ?= 0"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+"\nLIFE_SKIP_DEAD_QUANT ?= 0")
anchor="-DLIFE_FAST_INTERP=$(LIFE_FAST_INTERP)"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+" -DLIFE_SKIP_DEAD_QUANT=$(LIFE_SKIP_DEAD_QUANT)")
p.write_text(s)
print("Only skip INT8 quantization for cells not routed to neural kernel.")
