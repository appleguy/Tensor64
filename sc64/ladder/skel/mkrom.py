import numpy as np,sys
src,dst=sys.argv[1],sys.argv[2]
d=open(src,"rb").read(); end=0x1c9cd00+0x20000
n=(end-0x200000)//4
o=(np.arange(n,dtype=np.uint64)*4)&0xFFFFFFFF
w=(((o*0x9E3779B1)&0xFFFFFFFF)^0x5A5A5A5A).astype('>u4')
open(dst,"wb").write(d.ljust(0x200000,b"\0")+w.tobytes())
