#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <set>
#include <string>
#include <fstream>
#include <sstream>

struct Headless : ares::Platform {
    std::shared_ptr<mia::Pak> firmware, game;
    auto pak(ares::Node::Object node) -> std::shared_ptr<vfs::directory> override {
        return node->name() == "Nintendo 64" ? firmware->pak : game->pak;
    }
};

int main(int argc, char **argv) {
    if(argc < 4) {
        std::fprintf(stderr, "Usage: %s <rom> <out_dir> <max_frames> [target_frame...]\n", argv[0]);
        return 2;
    }
    const char *rom_path = argv[1];
    std::string out_dir = argv[2];
    unsigned max_frames = std::stoul(argv[3]);
    std::set<unsigned> target_frames;
    for(int i = 4; i < argc; ++i) {
        target_frames.insert(std::stoul(argv[i]));
    }

    Headless host;
    ares::platform = &host;
    host.firmware = mia::System::create("Nintendo 64");
    host.game = mia::Medium::create("Nintendo 64");
    if(host.firmware->load() != successful || host.game->load(rom_path) != successful) {
        std::fprintf(stderr, "Error loading ROM or firmware\n");
        return 3;
    }

    using namespace ares::Nintendo64;
    option("Enable GPU acceleration", false);
    option("Expansion Pak", true);
    option("Homebrew Mode", true);
    option("Deterministic Entropy", true);

    ares::Node::System root;
    if(!load(root, "[Nintendo] Nintendo 64 (NTSC)")) {
        std::fprintf(stderr, "Error loading N64 system\n");
        return 4;
    }
    auto slot = root->find<ares::Node::Port>("Cartridge Slot");
    if(!slot) {
        std::fprintf(stderr, "Error finding cartridge slot\n");
        return 5;
    }
    slot->allocate();
    slot->connect();
    root->power(false);
    vulkan.load(root);

    std::vector<u8> hidden(rdram.ram.size / 2, 0);
    rdram.hidden.data = hidden.data();

    auto &mem = static_cast<Memory::Writable&>(rdram.ram);

    unsigned highest_target = target_frames.empty() ? max_frames : *target_frames.rbegin();
    if(max_frames < highest_target + 1) max_frames = highest_target + 1;

    for(unsigned frame = 0; frame < max_frames; ++frame) {
        cpu.main();

        if(target_frames.find(frame) != target_frames.end()) {
            unsigned origin = vi.io.dramAddress;
            unsigned width = vi.io.width;
            unsigned depth = vi.io.colorDepth;
            bool serrate = vi.io.serrate;
            unsigned x_scale = vi.io.xscale;
            unsigned y_scale = vi.io.yscale;
            unsigned h_start = vi.io.hstart;
            unsigned h_end = vi.io.hend;
            unsigned v_start = vi.io.vstart;
            unsigned v_end = vi.io.vend;
            bool field = vi.io.field;

            // Determine visible dimensions
            unsigned out_width = width ? width : 320;
            unsigned out_height = 240;
            if(serrate) {
                out_height = 480;
            } else if(out_width == 160) {
                out_height = 120;
            } else if(out_width >= 640) {
                out_height = 480;
            }

            // Write metadata JSON
            char json_path[1024];
            std::snprintf(json_path, sizeof(json_path), "%s/frame_%06u.meta.json", out_dir.c_str(), frame);
            std::ofstream jf(json_path);
            jf << "{\n";
            jf << "  \"frame\": " << frame << ",\n";
            jf << "  \"vi\": {\n";
            jf << "    \"origin\": " << origin << ",\n";
            jf << "    \"width\": " << width << ",\n";
            jf << "    \"color_depth\": " << depth << ",\n";
            jf << "    \"serrate\": " << (serrate ? "true" : "false") << ",\n";
            jf << "    \"interlace\": " << (serrate ? "true" : "false") << ",\n";
            jf << "    \"field\": " << (field ? 1 : 0) << ",\n";
            jf << "    \"x_scale\": " << x_scale << ",\n";
            jf << "    \"y_scale\": " << y_scale << ",\n";
            jf << "    \"h_start\": " << h_start << ",\n";
            jf << "    \"h_end\": " << h_end << ",\n";
            jf << "    \"v_start\": " << v_start << ",\n";
            jf << "    \"v_end\": " << v_end << "\n";
            jf << "  },\n";
            jf << "  \"render_width\": " << out_width << ",\n";
            jf << "  \"render_height\": " << out_height << "\n";
            jf << "}\n";
            jf.close();

            // Dump raw decoded RGBA pixels and raw framebuffer
            std::vector<uint8_t> rgba(out_width * out_height * 4, 0);
            std::vector<uint8_t> raw_fb;
            size_t bytes_per_pixel = (depth == 3) ? 4 : 2;
            size_t fb_size = out_width * out_height * bytes_per_pixel;
            raw_fb.resize(fb_size, 0);

            if(origin + fb_size <= rdram.ram.size) {
                for(size_t i = 0; i < fb_size; ++i) {
                    raw_fb[i] = mem.read<Byte>(origin + i);
                }
            }

            if(depth == 2) {
                // 16 bpp RGBA 5551
                for(unsigned y = 0; y < out_height; ++y) {
                    for(unsigned x = 0; x < out_width; ++x) {
                        unsigned pixel_offset = origin + (y * out_width + x) * 2;
                        if(pixel_offset + 1 < rdram.ram.size) {
                            uint16_t pix = mem.read<Half>(pixel_offset);
                            uint8_t r = ((pix >> 11) & 0x1F) * 255 / 31;
                            uint8_t g = ((pix >> 6) & 0x1F) * 255 / 31;
                            uint8_t b = ((pix >> 1) & 0x1F) * 255 / 31;
                            uint8_t a = 255;
                            size_t out_idx = (y * out_width + x) * 4;
                            rgba[out_idx + 0] = r;
                            rgba[out_idx + 1] = g;
                            rgba[out_idx + 2] = b;
                            rgba[out_idx + 3] = a;
                        }
                    }
                }
            } else if(depth == 3) {
                // 32 bpp RGBA 8888
                for(unsigned y = 0; y < out_height; ++y) {
                    for(unsigned x = 0; x < out_width; ++x) {
                        unsigned pixel_offset = origin + (y * out_width + x) * 4;
                        if(pixel_offset + 3 < rdram.ram.size) {
                            uint32_t pix = mem.read<Word>(pixel_offset);
                            uint8_t r = (pix >> 24) & 0xFF;
                            uint8_t g = (pix >> 16) & 0xFF;
                            uint8_t b = (pix >> 8) & 0xFF;
                            uint8_t a = 255;
                            size_t out_idx = (y * out_width + x) * 4;
                            rgba[out_idx + 0] = r;
                            rgba[out_idx + 1] = g;
                            rgba[out_idx + 2] = b;
                            rgba[out_idx + 3] = a;
                        }
                    }
                }
            }

            char rgba_path[1024];
            std::snprintf(rgba_path, sizeof(rgba_path), "%s/frame_%06u.rgba", out_dir.c_str(), frame);
            std::ofstream rf(rgba_path, std::ios::binary);
            rf.write(reinterpret_cast<const char*>(rgba.data()), rgba.size());
            rf.close();

            char fb_path[1024];
            std::snprintf(fb_path, sizeof(fb_path), "%s/frame_%06u.rawfb", out_dir.c_str(), frame);
            std::ofstream fbf(fb_path, std::ios::binary);
            fbf.write(reinterpret_cast<const char*>(raw_fb.data()), raw_fb.size());
            fbf.close();

            std::printf("CAPTURED frame=%u origin=%u width=%u depth=%u serrate=%d field=%d\n",
                frame, origin, width, depth, (int)serrate, (int)field);
        }
    }

    root->unload();
    return 0;
}
