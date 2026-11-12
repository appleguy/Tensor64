// Headless, ABI-pinned Ares interpreter of the *linked* G3 ValueDot_Run ELF.
// No GUI, console, SC64, or filesystem writes. RSP CP0 SP-DMA emulated in-process
// against the exact 16KiB signed V bank, 512B weights and 256B output slices.
// The pinned Ares core performs the real MIPS/RSP scalar/VU instructions.
// Only transport of SP DMA is intercepted; never reimplement dot arithmetic.
#include <n64/n64.hpp>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <cstdio>

using namespace ares::Nintendo64;
static bool loaded=false;
static constexpr uint32_t V_BASE=0x100000, W_BASE=0x200000, O_BASE=0x300000;

extern "C" int t64_vsum_ares(const uint8_t *imem, unsigned imem_bytes,
                             const uint8_t *dmem, unsigned dmem_bytes,
                             unsigned entry, const int8_t *v_bank,
                             const int16_t *weights, int32_t *out,
                             uint32_t *instructions, uint32_t *dmas) {
  if(!imem || !dmem || !v_bank || !weights || !out || !instructions || !dmas ||
     imem_bytes>=4096 || dmem_bytes>4096 || (imem_bytes&3) ||
     entry>=imem_bytes || (entry&3)) return -1;
  if(!loaded) {
    rsp.load(std::make_shared<ares::Core::Object>("t64-g3-vsum-headless"));
    loaded=true;
  }
  rsp.recompiler.enabled=false;
  rsp.t64prof.active=false;
  rsp.pipeline={};
  rsp.pipeline.singleIssue=true;
  rsp.profile={};
  rsp.clock=0;
  rsp.dma={};
  rsp.status.halted=0;
  rsp.status.broken=0;
  rsp.status.interruptOnBreak=0;
  rsp.status.singleStep=0;
  rsp.status.full=0;
  rsp.vpu={};
  for(auto& r:rsp.ipu.r) r.u32=0;
  for(unsigned i=0;i<4096;i++) rsp.dmem.write<Byte>(i, i<dmem_bytes?dmem[i]:0);
  for(unsigned i=0;i<4096;i+=4) {
    uint32_t word=0;
    if(i<imem_bytes) word=(uint32_t(imem[i])<<24)|(uint32_t(imem[i+1])<<16)|
                           (uint32_t(imem[i+2])<<8)|imem[i+3];
    else if(i==imem_bytes) word=0x0000000d; // BREAK return sentinel
    rsp.imem.write<Word>(i,word);
  }
  // Entry is the symbol ValueDot_Run relative to .text, not rebuilt source.
  rsp.ipu.pc=entry;
  rsp.branch.setPc(entry);
  rsp.ipu.r[4].u32=V_BASE; // a0: physical input V bank
  rsp.ipu.r[5].u32=W_BASE; // a1: 512B signed Q15 weight codes
  rsp.ipu.r[6].u32=O_BASE; // a2: output
  rsp.ipu.r[31].u32=imem_bytes; // RA: BREAK at original linked .text end
  std::array<uint8_t, 512> wb{};
  for(unsigned i=0;i<256;i++) {
    uint16_t u=uint16_t(weights[i]);
    wb[2*i]=u>>8; wb[2*i+1]=u&0xff;
  }
  std::array<uint8_t,256> ob{};
  *dmas=0;
  *instructions=0;
  constexpr unsigned LIMIT=120000;
  while(!rsp.status.halted && *instructions<LIMIT) {
    rsp.instruction();
    ++*instructions;
    if(rsp.dma.busy.any()) {
      ++*dmas;
      if(*dmas>40) return -2; // 1 W + 16 V + 1 output expected
      const auto x=rsp.dma.current;
      // N64 SP DMA length register omits low three bits; the hardware
      // transfers 8-byte aligned chunks, inclusive of the encoded last.
      const unsigned num=(unsigned(x.length)&~7u)+8u;
      const unsigned addr=x.dramAddress;
      const unsigned dest=x.pbusAddress;
      // SP DMA skip is ignored by hardware for a single block (count=0).
      if(x.count || x.pbusRegion || (num&7) ||
         dest+num>4096 || (addr&7)) {
        std::fprintf(stderr,"ARES_DMA_BAD n=%u len=%u addr=%x dest=%x count=%u skip=%u region=%u\n",
          num,unsigned(x.length),addr,dest,unsigned(x.count),unsigned(x.skip),unsigned(x.pbusRegion));
        return -3;
      }
      const uint8_t* src=nullptr;
      unsigned offset=0;
      if(rsp.dma.busy.read) {
        if(addr>=V_BASE && addr+num<=V_BASE+16384) {
          src=reinterpret_cast<const uint8_t*>(v_bank);
          offset=addr-V_BASE;
        } else if(addr>=W_BASE && addr+num<=W_BASE+512) {
          src=wb.data();
          offset=addr-W_BASE;
        } else return -4;
        for(unsigned i=0;i<num;i++) rsp.dmem.write<Byte>(dest+i,src[offset+i]);
      } else if(rsp.dma.busy.write) {
        if(addr<O_BASE || addr+num>O_BASE+256) return -5;
        offset=addr-O_BASE;
        for(unsigned i=0;i<num;i++) ob[offset+i]=rsp.dmem.read<Byte>(dest+i);
      } else return -6;
      rsp.dma.busy={0,0};
      rsp.dma.full={0,0};
      rsp.dma.current.length=0xff8;
    }
  }
  if(!rsp.status.halted || !rsp.status.broken) return -7;
  if(*dmas!=18) return -8;
  // Production unpack_dots: each 8-lane group has eight signed 16-bit
  // MID words followed by eight signed 16-bit HI words, not interleaved i32.
  for(unsigned g=0;g<8;g++) for(unsigned k=0;k<8;k++) {
    const unsigned at=g*32+k*2;
    uint16_t mid=(uint16_t(ob[at])<<8)|ob[at+1];
    uint16_t hi=(uint16_t(ob[at+16])<<8)|ob[at+17];
    out[g*8+k]=int32_t((uint32_t(hi)<<16)|mid);
  }
  return 0;
}
