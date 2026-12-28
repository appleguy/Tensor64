"""Bounded CPU-only sanity check of the fixed power-of-two scale choice."""
import inspect
import json
import sys

from emit import HERE,compose,once
sys.path.insert(0,str(HERE.parent/"tinybrain"))
from v6_context_branch import compile_probe,run


def sweep(src):
    fd=compile_probe(src)
    try:
        result=subprocess.check_output([f"/proc/self/fd/{fd}"],pass_fds=(fd,),text=True)
    finally:
        os.close(fd)
    print(result,end="")


def program():
    src=compose("host")
    src=once(src,"static const float magnitude=0x1p-6f;\nenum { EXP_UP=4 };",
             "static float magnitude; static int EXP_UP;")
    return src[:src.index("int main(int argc,char **argv)")]+r"""int main(void)
{
    init_frequency();
    for(int down=4;down<=8;++down) {
        magnitude=1.0f/(1u<<down);
        for(EXP_UP=down-2;EXP_UP<=down+2;++EXP_UP) {
            for(unsigned id=1;id<PASS_LEN;id+=2) {
                set_case(id);
                k_fixture(shapes[0],0);
                set_value_fixture();
                build_phase(live_rows-1);
                oracle_layer();
                printf("%d %d %d %u %u %u %u %u\n",down,EXP_UP,live_rows,
                       distribution.terms,distribution.skip,distribution.zero,
                       distribution.far,distribution.wide);
            }
        }
    }
    return 0;
}
"""


def main():
    code="import os,sys,subprocess\n"+inspect.getsource(compile_probe)+inspect.getsource(sweep)
    host,_=run(code+f"\nsweep({program()!r})\n")
    grid={}
    for line in host:
        down,up,live,n,skip,zero,far,wide=map(int,line.split())
        grid.setdefault(f"-{down}/+{up}",{})[live]=dict(n=n,skip=skip,zero=zero,far=far,wide=wide)
    assert len(grid)==25 and all(len(x)==10 for x in grid.values())
    print(json.dumps(grid,indent=2))


if __name__=="__main__":
    main()
