// CPU-only frontend. The separately compiled AI translation unit calls this
// hook once per DAC sample, including decay samples when the DMA FIFO is empty.
// No platform audio resampler, host audio device, GPU or console transport.
#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static FILE* pcm;
static unsigned rate;
static unsigned seconds;
static unsigned long long frames, prelude, empty_frames;
static bool started;
static unsigned long long wanted;
static void word(unsigned v, int n) {
    for(int i=0;i<n;i++) std::fputc((v>>(i*8))&255, pcm);
}
extern "C" void t64_ai_sample(double l, double r, unsigned hz, unsigned active) {
    if(!started) {
        if(std::fabs(l)+std::fabs(r)<0.0001) { prelude++; return; }
        rate=hz; wanted=(unsigned long long)rate*seconds; started=true;
    }
    if(hz!=rate) { std::fprintf(stderr,"DAC rate changed\n"); std::exit(8); }
    if(frames>=wanted) return;
    for(double s : {l,r}) word((unsigned)(int)std::lrint(std::clamp(s,-1.0,0.999969)*32768),2);
    if(!active) empty_frames++;
    frames++;
}
struct Headless : ares::Platform {
    std::shared_ptr<mia::Pak> firmware, game;
    auto pak(ares::Node::Object n)->std::shared_ptr<vfs::directory> override {
        return n->name()=="Nintendo 64"?firmware->pak:game->pak;
    }
    auto audio(ares::Node::Audio::Stream s)->void override {
        // Drain platform resampling too, but the evidence tap precedes it.
        double scratch[2]; while(s->pending()) s->read(scratch);
    }
};
int main(int argc,char**argv) {
    if(argc!=4) return 2;
    seconds=std::strtoul(argv[3],nullptr,10);
    if(seconds<1||seconds>600) return 2;
    pcm=std::fopen(argv[2],"wb+"); if(!pcm) return 3;
    for(int i=0;i<44;i++) std::fputc(0,pcm);
    Headless host; ares::platform=&host;
    host.firmware=mia::System::create("Nintendo 64"); host.game=mia::Medium::create("Nintendo 64");
    if(host.firmware->load()!=successful||host.game->load(argv[1])!=successful) return 4;
    using namespace ares::Nintendo64;
    option("Enable GPU acceleration",false); option("Expansion Pak",true);
    option("Homebrew Mode",true); option("Deterministic Entropy",true);
    ares::Node::System root; if(!load(root,"[Nintendo] Nintendo 64 (NTSC)")) return 5;
    auto slot=root->find<ares::Node::Port>("Cartridge Slot"); if(!slot) return 6;
    slot->allocate(); slot->connect(); root->power(false); vulkan.load(root);
    std::vector<u8> hidden(rdram.ram.size/2,0); rdram.hidden.data=hidden.data();
    auto start=std::chrono::steady_clock::now();
    // cpu.main() returns on scheduler events, not one 60-Hz VI frame. Finish
    // from the recorded DAC-frame count; wall time independently bounds stalls.
    const auto deadline=start+std::chrono::seconds(2*seconds+120);
    for(unsigned long long returns=0;(!started||frames<wanted);returns++) {
        if(std::chrono::steady_clock::now()>=deadline) {
            std::fprintf(stderr,"capture wall timeout\n"); break;
        }
        cpu.main();
        if(returns%7200==0) std::fprintf(stderr,"frames=%llu rate=%u\n",frames,rate);
    }
    root->unload();
    std::rewind(pcm); std::fwrite("RIFF",1,4,pcm); word(36+frames*4,4);
    std::fwrite("WAVEfmt ",1,8,pcm); word(16,4); word(1,2); word(2,2);
    word(rate,4); word(rate*4,4); word(4,2); word(16,2);
    std::fwrite("data",1,4,pcm); word(frames*4,4); std::fclose(pcm);
    auto wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::printf("{\"evidence_class\":\"ARES_EMULATOR\",\"frames\":%llu,\"rate\":%u,\"prelude_frames\":%llu,\"empty_fifo_samples_diagnostic_only\":%llu,\"wall_seconds\":%.3f,\"gpu\":false}\n",frames,rate,prelude,empty_frames,wall);
    return started&&frames==wanted?0:7;
}
