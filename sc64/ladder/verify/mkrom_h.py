import numpy as np,sys
src,dst=sys.argv[1],sys.argv[2]
d=open(src,"rb").read(); end=0x1000000+0x40000
n=(end-0x200000)//4
x=(np.arange(n,dtype=np.uint64)*4)&0xFFFFFFFF
x=(x*0x9E3779B1)&0xFFFFFFFF; x^=x>>15; x=(x*0x85EBCA6B)&0xFFFFFFFF; x^=x>>13; x^=0x5A5A5A5A
open(dst,"wb").write(d.ljust(0x200000,b"\0")+x.astype('>u4').tobytes())
