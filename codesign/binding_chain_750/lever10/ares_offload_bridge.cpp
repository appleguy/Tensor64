// Headless Ares interpreter of the REAL, linked lever10 RSP instruction stream.
// The bridge supplies SP-DMA memory transport, not a CPU implementation of the
// integer kernels. It is not full-console emulation or physical DMA timing.
#include <n64/n64.hpp>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
using namespace ares::Nintendo64;
static bool loaded=false;
static constexpr uint32_t IN_BASE=0x100000, OUT_BASE=0x200000;
extern "C" int t64_offload_ares(const uint8_t *imem, unsigned imem_bytes,
  const uint8_t *dmem, unsigned dmem_bytes, unsigned entry,
  unsigned mode, const uint8_t *input, int32_t *out, uint32_t *instructions,
  uint64_t *cycles, uint32_t *dmas, uint32_t *dma_bytes) {
  const unsigned inlen=mode==0?2560:1024, outlen=mode==0?2560:32;
  if(!imem || !dmem || !input || !out || !instructions || !cycles ||
    !dmas || !dma_bytes || mode>1 || imem_bytes>=4096 ||
    dmem_bytes>4096 || (imem_bytes&3) || entry>=imem_bytes || (entry&3)) return -1;
  if(!loaded) { rsp.load(std::make_shared<ares::Core::Object>("t64-lever10-rsp")); loaded=true; }
  rsp.recompiler.enabled=false;
  rsp.t64prof.active=false;
  rsp.pipeline={}; rsp.pipeline.singleIssue=true;
  rsp.profile={}; rsp.clock=0; rsp.dma={};
  rsp.status.halted=0; rsp.status.broken=0;
  rsp.status.interruptOnBreak=0; rsp.status.singleStep=0; rsp.status.full=0;
  rsp.vpu={}; for(auto& r:rsp.ipu.r) r.u32=0;
  for(unsigned i=0;i<4096;i++) rsp.dmem.write<Byte>(i,i<dmem_bytes?dmem[i]:0);
  for(unsigned i=0;i<4096;i+=4) {
    uint32_t w=0;
    if(i<imem_bytes) w=(uint32_t(imem[i])<<24)|(uint32_t(imem[i+1])<<16)|
      (uint32_t(imem[i+2])<<8)|imem[i+3];
    else if(i==imem_bytes) w=0x0000000d; // return sentinel BREAK
    rsp.imem.write<Word>(i,w);
  }
  rsp.ipu.pc=entry; rsp.branch.setPc(entry);
  rsp.ipu.r[4].u32=IN_BASE; rsp.ipu.r[5].u32=OUT_BASE;
  rsp.ipu.r[31].u32=imem_bytes;
  std::array<uint8_t,2560> result{};
  *dmas=0; *dma_bytes=0; *instructions=0; *cycles=0;
  constexpr unsigned LIMIT=100000;
  while(!rsp.status.halted && *instructions<LIMIT) {
    rsp.instruction(); ++*instructions;
    if(rsp.dma.busy.any()) {
      ++*dmas; if(*dmas>8) return -2;
      const auto x=rsp.dma.current;
      unsigned num=(unsigned(x.length)&~7u)+8u;
      unsigned addr=x.dramAddress, dest=x.pbusAddress;
      if(x.count || x.pbusRegion || (num&7) || dest+num>4096 || (addr&7)) return -3;
      if(rsp.dma.busy.read) {
        if(addr<IN_BASE || addr+num>IN_BASE+inlen) return -4;
        for(unsigned i=0;i<num;i++) rsp.dmem.write<Byte>(dest+i,input[addr-IN_BASE+i]);
      } else if(rsp.dma.busy.write) {
        if(addr<OUT_BASE || addr+num>OUT_BASE+outlen) return -5;
        for(unsigned i=0;i<num;i++) result[addr-OUT_BASE+i]=rsp.dmem.read<Byte>(dest+i);
      } else return -6;
      *dma_bytes+=num;
      rsp.dma.busy={0,0}; rsp.dma.full={0,0}; rsp.dma.current.length=0xff8;
    }
  }
  if(!rsp.status.halted || !rsp.status.broken) return -7;
  if(*dmas!=(mode==0?4u:2u)) return -8;
  *cycles=rsp.pipeline.clocksTotal / 3;
  for(unsigned i=0;i<outlen/4;i++) {
    uint32_t x=(uint32_t(result[i*4])<<24)|(uint32_t(result[i*4+1])<<16)|
      (uint32_t(result[i*4+2])<<8)|result[i*4+3];
    out[i]=static_cast<int32_t>(x);
  }
  return 0;
}
