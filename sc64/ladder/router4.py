# Router: four independent row accumulators per pass over z. Each row keeps its original add order, so results are bit-identical.
import sys
p = sys.argv[1] + '/decode.h'
s = open(p).read()
a = '''    for (unsigned i=0;i<29;i++) {
        float scale=l1_half(l1_be16(p+29*512+2*i)),s=0;
        const int8_t *row=(const int8_t *)(p+512*i);
        for (unsigned c=0;c<512;c++) s+=w->z[c]*((float)row[c]*scale);
        w->route[i]=s;
    }'''
b = '''    for (unsigned i=0;i<28;i+=4) {
        float k0=l1_half(l1_be16(p+29*512+2*i)),k1=l1_half(l1_be16(p+29*512+2*i+2));
        float k2=l1_half(l1_be16(p+29*512+2*i+4)),k3=l1_half(l1_be16(p+29*512+2*i+6));
        float s0=0,s1=0,s2=0,s3=0;
        const int8_t *row=(const int8_t *)(p+512*i);
        for (unsigned c=0;c<512;c++) {
            float z=w->z[c];
            float a0=(float)row[c]*k0,a1=(float)row[c+512]*k1,a2=(float)row[c+1024]*k2,a3=(float)row[c+1536]*k3;
            a0=z*a0; a1=z*a1; a2=z*a2; a3=z*a3;
            s0+=a0; s1+=a1; s2+=a2; s3+=a3;
        }
        w->route[i]=s0; w->route[i+1]=s1; w->route[i+2]=s2; w->route[i+3]=s3;
    }
    {
        float scale=l1_half(l1_be16(p+29*512+2*28)),s=0;
        const int8_t *row=(const int8_t *)(p+512*28);
        for (unsigned c=0;c<512;c++) s+=w->z[c]*((float)row[c]*scale);
        w->route[28]=s;
    }'''
assert s.count(a) == 1
open(p, 'w').write(s.replace(a, b))
