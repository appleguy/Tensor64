"""Compile observer-only replacements into an isolated b21f5349 Ares build.

Run the stock build first, then stream this script to Python in its build
directory. Two original source units compile from transformed stdin.
The Ares checkout, installed application and V6S ROM are never edited.
"""
import json
from pathlib import Path
import shlex
import subprocess


HELPERS = r'''
// Private observer. No emulated state is written.
namespace v6obs {
int which = -1;
bool active = false, entered = false;
s64 sync_end = 0;
const bool enabled = std::getenv("T64_V6S_EDGES") != nullptr;

s64 cpu_master() {
  return s64(cpu.profile.cpuCycles) * 2 + cpu.Thread::clock - cpu.countClock;
}
s64 rsp_master() { return sync_end + rsp.Thread::clock; }

void row(const char* tag, s64 clock, u32 pc, u32 a=0, u32 b=0, u32 c=0, u32 d=0, s64 extra=0, bool subthread=false) {
  std::fprintf(stderr, "V6TRACE,%d,%s,%lld,%08x,%08x,%08x,%08x,%08x,%lld,%lld\n",
               which, tag, (long long)clock, pc, a, b, c, d, (long long)extra, (long long)(subthread ? sync_end : clock));
}
void count(u32 pc, u32 value) {
  if(!enabled) return;
  const char* tag = nullptr;
  switch(pc) {
  case 0x8000fd00:
    ++which;
    active = which == 2 || which == 3 || which == 10 || which == 11;
    entered = false;
    tag = "start";
    break;
  case 0x8000fde8: tag = "prime_end"; break;
  case 0x8000fe84: tag = "tail_start"; break;
  case 0x8000ff34: tag = "end"; break;
  }
  if(active && tag) row(tag,cpu_master(),pc,value);
  if(tag && pc == 0x8000ff34) active = false;
}

struct CpuInterval {
  const u32 pc = u32(cpu.ipu.pc);
  const bool reduce = active && pc >= 0x8000f280 && pc < 0x8000f6e0;
  const bool wait = active && pc >= 0x8000fb20 && pc < 0x8000fbb4;
  const s64 begin = reduce || wait ? cpu_master() : 0;
  CpuInterval() {
    if(wait && pc == 0x8000fb20)
      row("wait_enter",begin,pc,u32(cpu.ipu.r[4].u64),u32(cpu.ipu.r[5].u64),u32(cpu.ipu.r[31].u64));
  }
  ~CpuInterval() {
    if(reduce || wait)
      row(reduce ? "reduce_block" : "wait_block", begin, pc, u32(cpu.ipu.pc), 0, 0, 0, cpu_master());
  }
};
}
'''

DECLARATIONS = r'''
namespace v6obs {
extern bool active, entered;
s64 cpu_master();
s64 rsp_master();
void row(const char*, s64, u32, u32=0, u32=0, u32=0, u32=0, s64=0, bool=false);
}
'''


def insert(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f"unexpected source block {before!r}")
    return src.replace(before, after, 1)


def inline(src, directory, name, edits):
    member = directory / name
    local = member.read_text()
    for before, after in edits:
        local = insert(local,before,after)
    return insert(src, f'#include "{name}"', f'#line 1 "{member}"\n{local}\n')


def instrument_cpu(src, directory):
    src = insert(src, "CPU cpu;", "CPU cpu;\n" + HELPERS)
    src = insert(src, "auto CPU::synchronize() -> void {",
                 "auto CPU::synchronize() -> void {\n  if(v6obs::active) v6obs::sync_end = v6obs::cpu_master();")
    src = insert(src, "auto CPU::instructionStep() -> bool {",
                 "auto CPU::instructionStep() -> bool {\n  v6obs::CpuInterval interval;")
    return inline(src,directory,"interpreter-scc.cpp",[
        ("    data.bit(0,31) = effectiveCount() >> 1;",
         "    data.bit(0,31) = effectiveCount() >> 1;\n    v6obs::count(u32(ipu.pc), u32(data));"),
    ])


def instrument_rsp(src, directory):
    src = insert(src,"RSP rsp;","RSP rsp;\n" + DECLARATIONS)
    src = insert(src,"    } else {\n      instruction();\n    }",
                 r'''    } else {
      if(v6obs::active && !v6obs::entered) {
        v6obs::row("rsp_enter",v6obs::rsp_master(),ipu.pc,0,0,0,0,0,true);
        v6obs::entered = true;
      }
      instruction();
      if(v6obs::active && status.halted) {
        v6obs::row("rsp_exit",v6obs::rsp_master(),ipu.pc,0,0,0,0,0,true);
        v6obs::entered = false;
      }
    }''')
    src = inline(src,directory,"dma.cpp",[
        ("    dmaQueue((dma.current.length+8) / 8 * 3, thread);",
         r'''    dmaQueue((dma.current.length+8) / 8 * 3, thread);
    if(v6obs::active)
      v6obs::row("dma_start", (&thread == this) ? v6obs::rsp_master() : v6obs::cpu_master(),
        u32(cpu.ipu.pc), dma.current.pbusAddress | (u32(dma.current.pbusRegion)<<12),
        dma.current.dramAddress, dma.current.length+8, dma.busy.write,
        (dma.current.length+8) / 8 * 3, &thread == this);'''),
        ("    dma.busy = {0,0};",
         r'''    if(v6obs::active)
      v6obs::row("dma_complete",v6obs::rsp_master(),u32(cpu.ipu.pc),
        dma.current.pbusAddress, dma.current.dramAddress, dma.current.length+8,
        dma.busy.write, dma.clock, true);
    dma.busy = {0,0};'''),
    ])
    src = inline(src,directory,"io.cpp",[
        ("  debugger.ioSCC(Read, address, data);",
         r'''  if(v6obs::active && address == 4 && &thread != this)
    v6obs::row("status",v6obs::cpu_master(),u32(cpu.ipu.pc),u32(data));
  debugger.ioSCC(Read, address, data);'''),
        ("    else                 return dmem.write<Word>(address, data);",
         r'''    else {
      if(v6obs::active && &thread != this && (address & 0xff0) == 0xfc0)
        v6obs::row("config",v6obs::cpu_master(),u32(cpu.ipu.pc),address & 0xfff,data);
      return dmem.write<Word>(address, data);
    }'''),
        ("  n32 data = data_;\n\n  if(address == 0) {\n    //SP_PBUS_ADDRESS\n"
         "    dma.pending.pbusAddress",
         r'''  n32 data = data_;
  if(v6obs::active && &thread != this) {
    if(address == 2 || address == 3)
      v6obs::row("dma_len",v6obs::cpu_master(),u32(cpu.ipu.pc),address,data_,
                 dma.busy.any(),dma.full.any());
    if(address == 4 && data.bit(0) && !data.bit(1))
      v6obs::row("launch",v6obs::cpu_master(),u32(cpu.ipu.pc),data_,ipu.pc);
  }

  if(address == 0) {
    //SP_PBUS_ADDRESS
    dma.pending.pbusAddress'''),
    ])
    return inline(src,directory,"interpreter-ipu.cpp",[
        ("auto RSP::BREAK() -> void {",
         r'''auto RSP::BREAK() -> void {
  if(v6obs::active) v6obs::row("rsp_break",v6obs::rsp_master(),ipu.pc,0,0,0,0,0,true);'''),
    ])


def compile_unit(db, name, transform):
    item, = (c for c in db if Path(c["file"]).as_posix().endswith(f"/n64/{name}/{name}.cpp"))
    path = Path(item["file"])
    root = path.parents[3]
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    if not revision.startswith("b21f53493c531418e5c1909b38fbb1038b302de5"):
        raise ValueError(f"untested Ares: {revision}")
    command = shlex.split(item["command"])
    i = command.index(str(path))
    command[i:i+1] = ["-iquote",str(path.parent),"-x","c++","-"]
    print(f"Streaming observer for {path.name} ({revision})",flush=True)
    src = f'#line 1 "{path}"\n' + transform(path.read_text(),path.parent)
    subprocess.run(command,cwd=item["directory"],input=src,text=True,check=True)


db = json.loads(Path("compile_commands.json").read_text())
compile_unit(db,"cpu",instrument_cpu)
compile_unit(db,"rsp",instrument_rsp)

# A direct archive/relink preserves the two objects. Ninja's ordinary
# dependency check would replace them with the uninstrumented compilation.
commands = subprocess.check_output(["ninja","-t","commands","desktop-ui"],text=True).splitlines()
archive, = (s for s in commands if " -E rm -f ares/libares.a " in s)
link, = (s for s in commands if " -o desktop-ui/ares.app/Contents/MacOS/ares " in s)
for command in (archive,link):
    subprocess.run(command,shell=True,check=True)
