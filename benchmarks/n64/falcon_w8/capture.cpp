#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string_view>
#include <vector>

struct Headless : ares::Platform {
    std::shared_ptr<mia::Pak> firmware, game;
    auto pak(ares::Node::Object node) -> std::shared_ptr<vfs::directory> override {
        return node->name() == "Nintendo 64" ? firmware->pak : game->pak;
    }
};

int main(int argc, char **argv) {
    if(argc != 2) return 2;
    using namespace ares::Nintendo64;
    using Clock = std::chrono::steady_clock;
    Headless host; ares::platform = &host;
    host.firmware = mia::System::create("Nintendo 64");
    host.game = mia::Medium::create("Nintendo 64");
    if(host.firmware->load() != successful || host.game->load(argv[1]) != successful) return 3;
    option("Enable GPU acceleration", false);
    option("Expansion Pak", true);
    option("Homebrew Mode", true);
    option("Deterministic Entropy", true);
    ares::Node::System root;
    if(!load(root, "[Nintendo] Nintendo 64 (NTSC)")) return 4;
    auto slot = root->find<ares::Node::Port>("Cartridge Slot");
    if(!slot) return 5;
    slot->allocate();
    slot->connect();
    root->power(false);
    vulkan.load(root);
    std::vector<u8> hidden(rdram.ram.size / 2, 0);
    rdram.hidden.data = hidden.data();
    if(cartridge.ram.size != 32768 || rdram.ram.size != 8388608) return 6;

    const auto stop = Clock::now() + std::chrono::minutes(30);
    auto poll = Clock::now();
    unsigned prior_size = 0;
    int rc = 8;
    for(uint64_t batches = 1; ; ++batches) {
        cpu.main();
        auto now = Clock::now();
        if(now < poll && now < stop) continue;
        poll = now + std::chrono::seconds(10);
        cartridge.save();
        auto fp = host.game->pak->read("save.ram");
        if(!fp || fp->size() != 32768) { rc=6; break; }
        std::vector<u8> bytes(32768);
        fp->read(bytes.data(), bytes.size());
        unsigned size = (unsigned(bytes[8]) << 24) | (unsigned(bytes[9]) << 16)
                      | (unsigned(bytes[10]) << 8) | unsigned(bytes[11]);
        unsigned rows = 0;
        bool done = false, error = false;
        auto valid = !memcmp(bytes.data(), "T64LOG01", 8) && size > 0 && size < 32752
                     && bytes[size + 15] == '\n';
        if(valid) {
            std::string_view log((const char*)bytes.data()+16, size);
            auto text = log;
            while(!text.empty()) {
                auto end = text.find('\n');
                if(end == text.npos) break;
                auto line = text.substr(0, end);
                rows += line.starts_with("T64BENCH,FALCON_TOKEN,");
                done |= line == "T64BENCH,SMOL_RUN_DONE,1";
                error |= line == "T64BENCH,SMOL_RUN_DONE,0" ||
                         line.starts_with("T64BENCH,SMOL_ERROR,");
                text.remove_prefix(end+1);
            }
            if(size != prior_size || now >= stop) {
                std::ofstream save("capture.sram.tmp", std::ios::binary | std::ios::trunc);
                save.write((const char*)bytes.data(), bytes.size());
                save.close();
                if(!save || std::rename("capture.sram.tmp", "capture.sram")) { rc=7; break; }
            }
            prior_size = size;
        }
        std::printf("batches=%llu pc=%08x valid=%u bytes=%u rows=%u done=%u error=%u\n",
                    (unsigned long long)batches, (unsigned)cpu.ipu.pc, valid,
                    valid ? size : 0, rows, done, error);
        std::fflush(stdout);
        if(error) { rc=9; break; }
        if(done) { rc=0; break; } // The independent checker determines parity.
        if(now >= stop) break;
    }
    root->unload();
    return rc;
}
