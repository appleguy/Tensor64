// Adapted from the repository's existing SCO-292 CPU-only ares boot runner.
// No window, GPU API, cartridge transport or physical-console access.
#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Headless : ares::Platform {
    std::shared_ptr<mia::Pak> firmware,game;
    auto pak(ares::Node::Object n)->std::shared_ptr<vfs::directory> override {
        return n->name()=="Nintendo 64"?firmware->pak:game->pak;
    }
};
int main(int argc,char**argv) {
    if(argc!=3)return 2;
    Headless host;ares::platform=&host;
    host.firmware=mia::System::create("Nintendo 64");host.game=mia::Medium::create("Nintendo 64");
    if(host.firmware->load()!=successful||host.game->load(argv[1])!=successful)return 3;
    using namespace ares::Nintendo64;
    option("Enable GPU acceleration",false);option("Expansion Pak",true);
    option("Homebrew Mode",true);option("Deterministic Entropy",true);
    ares::Node::System root;if(!load(root,"[Nintendo] Nintendo 64 (NTSC)"))return 4;
    auto slot=root->find<ares::Node::Port>("Cartridge Slot");if(!slot)return 5;
    slot->allocate();slot->connect();root->power(false);vulkan.load(root);
    std::vector<u8> hidden(rdram.ram.size/2,0);rdram.hidden.data=hidden.data();
    unsigned address=std::strtoul(argv[2],nullptr,10);
    auto read=[&](unsigned off){return (unsigned)static_cast<Memory::Writable&>(rdram.ram).read<Word>(address+off*4);};
    for(unsigned vi=0;vi<1200;vi++) {
        cpu.main();
        if(read(0)==0x43414431u) {
            if(read(1)!=256)return 7;
            std::puts("frame,frame_ticks,texture_build_ticks,upload_record_ticks,model_ticks,upload");
            for(unsigned f=0;f<256;f++)std::printf("%u,%u,%u,%u,%u,%u\n",f,read(2+f*5),read(3+f*5),read(4+f*5),read(5+f*5),read(6+f*5));
            root->unload();return 0;
        }
    }
    std::fprintf(stderr,"bounded guest timeout pc=%08x count=%u\n",(unsigned)cpu.ipu.pc,read(1));
    root->unload();return 6;
}
