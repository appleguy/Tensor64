// Bounded headless diagnostic derived from scripts/ares_park_smoke.cpp.
#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <chrono>
#include <cstdio>
#include <vector>
static bool reached_failure_loop = false;
struct Headless : ares::Platform {
  std::shared_ptr<mia::Pak> firmware, game;
  auto pak(ares::Node::Object node) -> std::shared_ptr<vfs::directory> override {
    return node->name() == "Nintendo 64" ? firmware->pak : game->pak;
  }
  auto log(ares::Node::Debugger::Tracer::Tracer, string_view message) -> void override {
    unsigned long long pc = (unsigned long long)ares::Nintendo64::cpu.ipu.pc;
    if ((unsigned)pc == 0x8001e440) reached_failure_loop = true;
    if ((unsigned)pc >= 0x8001e2e0 && (unsigned)pc < 0x8001e730) {
      std::fprintf(stderr, "TRACE %.*s v0=%08llx v1=%08llx a0=%08llx\n", (int)message.size(), message.data(),
        (unsigned long long)ares::Nintendo64::cpu.ipu.r[2].u64,
        (unsigned long long)ares::Nintendo64::cpu.ipu.r[3].u64,
        (unsigned long long)ares::Nintendo64::cpu.ipu.r[4].u64);
    }
  }
  auto status(string_view message) -> void override { std::fprintf(stderr, "ARES_STATUS %.*s\n", (int)message.size(), message.data()); }
};
int main(int argc, char** argv) {
  if(argc != 2) return 2;
  Headless host; ares::platform = &host;
  host.firmware = mia::System::create("Nintendo 64"); host.game = mia::Medium::create("Nintendo 64");
  if(host.firmware->load() != successful || host.game->load(argv[1]) != successful) return 3;
  using namespace ares::Nintendo64;
  option("Enable GPU acceleration", false); option("Expansion Pak", true);
  option("Homebrew Mode", true); option("Deterministic Entropy", true);
  if(vulkan.enable || vulkan.implementation) { std::fprintf(stderr,"GPU_GUARD_FAIL before load\n"); return 4; }
  ares::Node::System root;
  if(!load(root,"[Nintendo] Nintendo 64 (NTSC)")) return 5;
  auto slot = root->find<ares::Node::Port>("Cartridge Slot");
  if(!slot) return 6;
  slot->allocate(); slot->connect(); root->power(false);
  if(vulkan.enable || vulkan.implementation) { std::fprintf(stderr,"GPU_GUARD_FAIL before backend\n"); return 7; }
  vulkan.load(root);
  if(vulkan.enable || vulkan.implementation) { std::fprintf(stderr,"GPU_GUARD_FAIL after backend\n"); return 8; }
  std::fprintf(stderr,"GPU_GUARD_PASS enable=0 implementation=null\n");
  std::vector<u8> hidden(rdram.ram.size / 2, 0); rdram.hidden.data = hidden.data();
  cpu.debugger.tracer.instruction->setDepth(0);
  cpu.debugger.tracer.instruction->setMask(true);
  cpu.debugger.tracer.instruction->setEnabled(true);
  auto start = std::chrono::steady_clock::now(); unsigned frame = 0;
  while(!reached_failure_loop && frame < 1200 && std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count() < 90.0) {
    cpu.main(); ++frame;
    if(frame == 1 || frame % 60 == 0) {
      std::printf("PROGRESS frame=%u pc=%08llx exception=%u epc=%08llx vi_origin=%u vi_width=%u\n", frame,
        (unsigned long long)cpu.ipu.pc, (unsigned)cpu.scc.cause.exceptionCode,
        (unsigned long long)cpu.scc.epc, (unsigned)vi.io.dramAddress, (unsigned)vi.io.width);
      std::fflush(stdout);
    }
  }
  std::printf("STOP frames=%u wall_seconds=%.3f pc=%08llx ra=%08llx\n",frame,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),(unsigned long long)cpu.ipu.pc,(unsigned long long)cpu.ipu.r[31].u64);
  root->unload(); return 0;
}
