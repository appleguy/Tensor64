// HOST/EMULATOR: calls the existing pinned profiler build's RSP engine.
// No ROM, GUI, console, DMA, or timing claim. Single caller only.
#include <n64/n64.hpp>
#include <cstring>

using namespace ares::Nintendo64;
extern "C" int equiv_execute(const uint32_t* words, const uint8_t* initial,
                              uint8_t* dmem, uint32_t* gpr, uint16_t* vectors,
                              uint64_t* acc, uint16_t* flags, unsigned limit) {
  static bool initialized = false;
  if (!initialized) {
    rsp.load(std::make_shared<ares::Core::Object>("rsp-equiv"));
    initialized = true;
  }
  rsp.recompiler.enabled = false;
  rsp.t64prof.active = false;
  rsp.pipeline = {};
  rsp.pipeline.singleIssue = true;
  rsp.profile = {};
  rsp.clock = 0;
  rsp.status.halted = 0;
  rsp.status.broken = 0;
  rsp.status.interruptOnBreak = 0;
  rsp.branch.setPc(0);
  rsp.ipu.pc = 0;
  for (auto& r : rsp.ipu.r) r.u32 = 0;
  rsp.vpu = {};
  for (unsigned i=0; i<4096; ++i) rsp.dmem.write<Byte>(i, initial[i]);
  for (unsigned i=0; i<1024; ++i) rsp.imem.write<Word>(4*i, words[i]);
  unsigned steps = 0;
  while (!rsp.status.halted && steps < limit) { rsp.instruction(); ++steps; }
  if (!rsp.status.halted || !rsp.status.broken) return -1;
  for (unsigned i=0; i<4096; ++i) dmem[i] = rsp.dmem.read<Byte>(i);
  for (unsigned i=0; i<32; ++i) gpr[i] = rsp.ipu.r[i].u32;
  for (unsigned r=0; r<32; ++r)
    for (unsigned n=0; n<8; ++n) vectors[8*r+n] = rsp.vpu.r[r].u16(n);
  for (unsigned n=0; n<8; ++n) acc[n] = rsp.accumulatorGet(n);
  flags[0] = flags[1] = flags[2] = 0;
  for (unsigned n=0; n<8; ++n) {
    flags[0] |= unsigned(rsp.vpu.vcol.get(n)) << n | unsigned(rsp.vpu.vcoh.get(n)) << (8+n);
    flags[1] |= unsigned(rsp.vpu.vccl.get(n)) << n | unsigned(rsp.vpu.vcch.get(n)) << (8+n);
    flags[2] |= unsigned(rsp.vpu.vce.get(n)) << n;
  }
  return int(steps);
}
