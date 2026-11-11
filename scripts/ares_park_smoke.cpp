#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <cstdio>
#include <vector>
struct Headless : ares::Platform {
    std::shared_ptr<mia::Pak> firmware, game;
    auto pak(ares::Node::Object node) -> std::shared_ptr<vfs::directory> override {
        return node->name() == "Nintendo 64" ? firmware->pak : game->pak;
    }
};
int main(int argc, char **argv) {
    if(argc != 2) return 2;
    Headless host; ares::platform = &host;
    host.firmware = mia::System::create("Nintendo 64");
    host.game = mia::Medium::create("Nintendo 64");
    if(host.firmware->load() != successful || host.game->load(argv[1]) != successful) return 3;
    using namespace ares::Nintendo64;
    option("Enable GPU acceleration", false); option("Expansion Pak", true);
    option("Homebrew Mode", true); option("Deterministic Entropy", true);
    ares::Node::System root;
    if(!load(root, "[Nintendo] Nintendo 64 (NTSC)")) return 4;
    auto slot = root->find<ares::Node::Port>("Cartridge Slot");
    if(!slot) return 5;
    slot->allocate(); slot->connect(); root->power(false);
    vulkan.load(root);
    std::vector<u8> hidden(rdram.ram.size / 2, 0); rdram.hidden.data = hidden.data();
    for(unsigned frame=0; frame<1200; ++frame) {
        cpu.main();
        if(vi.io.colorDepth != 2 || vi.io.width != 160 || !vi.io.dramAddress) continue;
        unsigned origin = vi.io.dramAddress, count=0, white=0, black=0;
        auto &mem = static_cast<Memory::Writable&>(rdram.ram);
        for(unsigned i=0; i<160*120; ++i) {
            unsigned pixel = mem.read<Half>(origin+i*2) & 0xfffe;
            if(pixel) ++count; else ++black;
            if(pixel == 0xfffe) ++white;
        }
        if(frame >= 200 && white > 100 && black > 1000) {
            std::printf("PASS origin=%u width=%u nonblack=%u white=%u black=%u frame=%u\n",origin,(unsigned)vi.io.width,count,white,black,frame);
            root->unload(); return 0;
        }
    }
    std::fprintf(stderr,"FAIL pc=%08x depth=%u width=%u origin=%u\n",(unsigned)cpu.ipu.pc,(unsigned)vi.io.colorDepth,(unsigned)vi.io.width,(unsigned)vi.io.dramAddress);
    root->unload(); return 1;
}
