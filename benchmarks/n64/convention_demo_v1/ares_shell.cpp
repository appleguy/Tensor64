// CPU-only Ares frontend: actual joypad inputs and guest framebuffer snapshots.
#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
struct InputEvent { unsigned ms,buttons; };
struct Host:ares::Platform {
    std::shared_ptr<mia::Pak> firmware,game;
    unsigned buttons=0;
    auto pak(ares::Node::Object n)->std::shared_ptr<vfs::directory> override {
        return n->name()=="Nintendo 64"?firmware->pak:game->pak;
    }
    auto input(ares::Node::Input::Input n)->void override {
        if(auto b=n->cast<ares::Node::Input::Button>()) {
            unsigned bit=n->name()=="Up"?1:n->name()=="Down"?2:n->name()=="A"?4:n->name()=="B"?8:0;
            b->setValue((buttons&bit)!=0);
        }
    }
};
int main(int argc,char **argv) {
    if(argc!=7 && argc!=9) { std::fprintf(stderr,"usage: ares_shell ROM PROBE_ADDRESS OUT_DIR INPUT_TSV MS WALL_SECONDS [COMMITS_ADDR COUNT_ADDR]\n"); return 2; }
    unsigned address=std::strtoul(argv[2],nullptr,0)&0x1fffffff;
    unsigned duration=std::strtoul(argv[5],nullptr,10),wall_limit=std::strtoul(argv[6],nullptr,10);
    if(duration<1000 || duration>1800000 || wall_limit>7200) return 2;
    unsigned commits=argc==9?(std::strtoul(argv[7],nullptr,0)&0x1fffffff):0;
    unsigned commits_n=argc==9?(std::strtoul(argv[8],nullptr,0)&0x1fffffff):0;
    std::vector<InputEvent> events;
    std::ifstream script(argv[4]); if(!script) return 3;
    for(std::string s;std::getline(script,s);) {
        if(s.empty()||s[0]=='#') continue;
        InputEvent e; if(std::sscanf(s.c_str(),"%u %u",&e.ms,&e.buttons)!=2 || e.buttons>15 || (!events.empty()&&e.ms<events.back().ms)) return 3;
        events.push_back(e);
    }
    Host host; ares::platform=&host;
    host.firmware=mia::System::create("Nintendo 64"); host.game=mia::Medium::create("Nintendo 64");
    if(host.firmware->load()!=successful||host.game->load(argv[1])!=successful) return 4;
    using namespace ares::Nintendo64;
    option("Enable GPU acceleration",false); option("Expansion Pak",true);
    option("Homebrew Mode",true); option("Deterministic Entropy",true);
    ares::Node::System root; if(!load(root,"[Nintendo] Nintendo 64 (NTSC)")) return 5;
    auto cart=root->find<ares::Node::Port>("Cartridge Slot");
    auto pad=root->find<ares::Node::Port>("Controller Port 1");
    if(!cart||!pad) return 6;
    cart->allocate(); cart->connect(); pad->allocate("Gamepad"); pad->connect();
    root->power(false); vulkan.load(root);
    std::vector<u8> hidden(rdram.ram.size/2,0); rdram.hidden.data=hidden.data();
    auto read=[&](unsigned off)->unsigned { return (unsigned)static_cast<Memory::Writable&>(rdram.ram).read<Word>(address+4*off); };
    auto start=std::chrono::steady_clock::now();
    unsigned seen=0,ms=0,frames=0,heap_min=~0u,heap_max=0,last_state=~0u,last_frame=~0u;
    size_t next=0; unsigned snapshots=0; bool answered=false; unsigned copied=0;
    unsigned transitions=0,replays_seen=0;
    FILE *ids=nullptr;
    if(commits) { ids=std::fopen((std::string(argv[3])+"/committed_ids.txt").c_str(),"w"); if(!ids) return 8; }
    while(ms<duration && std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<wall_limit) {
        cpu.main();
        if(read(0)==0x5436444du && cpu.scc.status.exceptionLevel && cpu.scc.cause.exceptionCode) {
            std::fprintf(stderr,"CPU_EXCEPTION code=%u epc=%08llx bad_address=%08llx guest_ms=%u\n",
                (unsigned)cpu.scc.cause.exceptionCode,(unsigned long long)cpu.scc.epc,
                (unsigned long long)cpu.scc.badVirtualAddress,ms);
            if(ids) std::fclose(ids);
            return 10;
        }
        if(read(0)!=0x5436444du || read(7)==last_frame) continue;
        last_frame=read(7); frames++;
        unsigned observed_ms=read(8);
        if(observed_ms+100<ms) {
            std::fprintf(stderr,"GUEST_RESET previous_ms=%u new_ms=%u state=%u committed=%u\n",
                ms,observed_ms,last_state,copied);
            if(ids) std::fclose(ids);
            return 11;
        }
        ms=observed_ms;
        while(next<events.size() && ms>=events[next].ms) host.buttons=events[next++].buttons;
        unsigned state=read(1),heap=read(6);
        if(commits) {
            unsigned count=static_cast<Memory::Writable&>(rdram.ram).read<Word>(commits_n);
            if(count>256) return 7;
            while(copied<count) {
                unsigned id=static_cast<Memory::Writable&>(rdram.ram).read<Word>(commits+4*copied++);
                std::fprintf(ids,"%u\n",id); std::fflush(ids);
            }
        }
        heap_min=std::min(heap_min,heap); heap_max=std::max(heap_max,heap);
        if(state<6) seen|=1u<<state;
        if(state==2 && read(9)<32) replays_seen|=1u<<read(9);
        if(state!=last_state) {
            transitions++;
            std::printf("STATE ms=%u state=%u selected=%u committed=%u heap=%u\n",ms,state,read(2),read(3),heap); std::fflush(stdout);
            last_state=state;
        }
        unsigned shot=state;
        if(state==4 && read(3)>=4) shot=6;
        if(shot<7 && !(snapshots&(1u<<shot))) {
            unsigned fb=read(4),stride=read(5);
            if(fb+stride*240>rdram.ram.size || stride<512) return 7;
            std::string path=std::string(argv[3])+"/state-"+std::to_string(shot)+".ppm";
            FILE *f=std::fopen(path.c_str(),"wb"); if(!f) return 8;
            std::fprintf(f,"P6\n256 240\n255\n");
            for(unsigned y=0;y<240;y++) for(unsigned x=0;x<256;x++) {
                unsigned pixel=static_cast<Memory::Writable&>(rdram.ram).read<Half>(fb+y*stride+x*2);
                unsigned char rgb[]={(unsigned char)(((pixel>>11)&31)*255/31),
                    (unsigned char)(((pixel>>6)&31)*255/31),(unsigned char)(((pixel>>1)&31)*255/31)};
                std::fwrite(rgb,1,3,f);
            }
            std::fclose(f); snapshots|=1u<<shot;
        }
        if(commits && state==5) { answered=true; break; }
    }
    double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    root->unload();
    if(ids) std::fclose(ids);
    std::printf("{\"evidence_class\":\"ARES_EMULATOR\",\"emulated_ms\":%u,\"frames_observed\":%u,\"states_mask\":%u,\"transitions\":%u,\"replays_mask\":%u,\"heap_min\":%u,\"heap_max\":%u,\"wall_seconds\":%.3f,\"gpu\":false,\"live_backend\":%s,\"committed_tokens\":%u}\n",ms,frames,seen,transitions,replays_seen,heap_min,heap_max,wall,commits?"true":"false",copied);
    return (commits?(answered&&copied>0):ms>=duration) && heap_max<=8357228 ? 0:9;
}
