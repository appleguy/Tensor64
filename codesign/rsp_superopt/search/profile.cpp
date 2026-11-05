// Host-only adapter to the existing Ares profiler archive. No shared Ares edits.
#include <n64/n64.hpp>
using namespace ares::Nintendo64;

// Per-PC triples are clocks (Ares triple units), stalls, dual-issue slots.
extern "C" int search_profile(const uint32_t* words, const uint8_t* initial,
                              uint8_t* dmem, uint64_t* counters, unsigned limit) {
  static bool initialized = false;
  if (!initialized) {
    rsp.load(std::make_shared<ares::Core::Object>("rsp-search"));
    initialized = true;
  }
  rsp.recompiler.enabled = false;
  rsp.t64prof.active = false;
  rsp.pipeline = {};
  rsp.pipeline.singleIssue = true;
  rsp.profile = {};
  rsp.clock = 0;
  rsp.status.halted = rsp.status.broken = rsp.status.interruptOnBreak = 0;
  rsp.branch.setPc(0);
  rsp.ipu.pc = 0;
  for (auto& r : rsp.ipu.r) r.u32 = 0;
  rsp.vpu = {};
  for (unsigned i=0; i<4096; ++i) rsp.dmem.write<Byte>(i, initial[i]);
  for (unsigned i=0; i<1024; ++i) rsp.imem.write<Word>(4*i, words[i]);
  for (unsigned i=0; i<7168; ++i) counters[i] = 0;
  unsigned steps = 0;
  while (!rsp.status.halted && steps < limit) {
    unsigned pc = (rsp.ipu.pc & 4095) / 4;
    auto prior = rsp.pipeline;
    auto op0 = rsp.decoderEXECUTE(words[pc]);
    rsp.instruction();
    prior.current = {};
    prior.issue(op0);
    if (rsp.pipeline.dblIssueCount) prior.issue(rsp.decoderEXECUTE(words[(pc+1)&1023]));
    unsigned scalar = 0, vector = 0, memory = 0;
    if (prior.current.rRead & prior.previous[0].rWrite) scalar = 2;
    else if (prior.current.rRead & prior.previous[1].rWrite) scalar = 1;
    for (unsigned j=0; j<scalar; ++j) prior.stall();
    if (prior.current.vRead & prior.previous[0].vWrite) vector = 3;
    else if (prior.current.vRead & prior.previous[1].vWrite) vector = 2;
    else if (prior.current.vRead & prior.previous[2].vWrite) vector = 1;
    for (unsigned j=0; j<vector; ++j) prior.stall();
    if (prior.current.store) while (prior.previous[1].load) { prior.stall(); ++memory; }
    unsigned accounted = scalar + vector + memory;
    if (accounted > unsigned(rsp.pipeline.stallCount)) return -2;
    counters[3072+4*pc] += scalar;
    counters[3072+4*pc+1] += vector;
    counters[3072+4*pc+2] += memory;
    counters[3072+4*pc+3] += unsigned(rsp.pipeline.stallCount)-accounted;
    counters[3*pc] += unsigned(rsp.pipeline.clocks);
    counters[3*pc+1] += unsigned(rsp.pipeline.stallCount);
    counters[3*pc+2] += unsigned(rsp.pipeline.dblIssueCount);
    ++steps;
  }
  if (!rsp.status.halted || !rsp.status.broken) return -1;
  for (unsigned i=0; i<4096; ++i) dmem[i] = rsp.dmem.read<Byte>(i);
  return int(steps);
}
