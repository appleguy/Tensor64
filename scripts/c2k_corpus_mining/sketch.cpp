// Scaled MinHash of 8-token shingles. Query containment against the union of
// reference documents using a three-probe Bloom filter. EOS breaks the window.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr size_t width = 8;
constexpr uint64_t base = 1000003;
uint64_t scramble(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Window {
    uint16_t ring[width]{};
    size_t pos = 0, filled = 0;
    uint64_t hash = 0, power = 1;
    Window() { for (size_t i = 0; i < width; ++i) power *= base; }
    bool add(uint16_t token, uint64_t &sample) {
        if (token == 0) { pos = filled = hash = 0; return false; }
        hash = hash * base + token;
        if (filled == width) hash -= power * ring[pos];
        else ++filled;
        ring[pos] = token;
        pos = (pos + 1) % width;
        if (filled != width) return false;
        sample = scramble(hash);
        return (sample & 15) == 0;
    }
};
bool probe(uint8_t *bits, uint64_t mask, uint64_t hash, bool insert) {
    uint64_t offset = hash >> 4, step = scramble(hash ^ 1996) | 1;
    bool found = true;
    for (int i = 0; i < 3; ++i, offset += step) {
        uint64_t bit = offset & mask;
        uint8_t &byte = bits[bit >> 3];
        uint8_t flag = 1u << (bit & 7);
        found = found && (byte & flag);
        if (insert) byte |= flag;
    }
    return found;
}
}
extern "C" int index_bin(const char *path, uint8_t *bits, uint64_t mask,
                         uint64_t *tokens, uint64_t *samples) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return 1;
    std::array<uint16_t, 131072> buffer;
    Window window;
    while (input) {
        input.read(reinterpret_cast<char *>(buffer.data()), sizeof(buffer));
        auto bytes = input.gcount();
        if (bytes % 2) return 2;
        for (size_t i = 0; i < static_cast<size_t>(bytes / 2); ++i) {
            if (buffer[i] >= 2048) return 3;
            uint64_t hash;
            if (window.add(buffer[i], hash)) {
                probe(bits, mask, hash, true);
                ++*samples;
            }
            ++*tokens;
        }
    }
    return input.eof() ? 0 : 4;
}
extern "C" void score(const uint16_t *ids, size_t length, uint8_t *reference,
                      uint8_t *accepted, uint64_t mask, uint32_t *result) {
    Window window;
    std::vector<uint64_t> hashes;
    for (size_t i = 0; i < length; ++i) {
        uint64_t hash;
        if (window.add(ids[i], hash)) hashes.push_back(hash);
    }
    std::sort(hashes.begin(), hashes.end());
    hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
    uint32_t base_hits = 0, union_hits = 0;
    for (auto h : hashes) {
        bool known = probe(reference, mask, h, false);
        base_hits += known;
        union_hits += known || probe(accepted, mask, h, false);
    }
    result[0] = hashes.size(); result[1] = base_hits; result[2] = union_hits;
    if (hashes.size() >= 4 && union_hits * 100 < hashes.size() * 65) {
        for (auto h : hashes) probe(accepted, mask, h, true);
    }
}
