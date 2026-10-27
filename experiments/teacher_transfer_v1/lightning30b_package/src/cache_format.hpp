#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace t64 {

struct RequestedRow {
    uint32_t prompt_position = 0;
    uint32_t student_position = 0;
    int32_t gold_teacher_id = -1;
    uint32_t gold_student_id = 0;
};

struct Request {
    std::string sample_id;
    std::vector<int32_t> prompt_ids;
    std::vector<RequestedRow> rows;
};

inline uint32_t read_u32(std::istream & in) {
    unsigned char b[4];
    if (!in.read(reinterpret_cast<char *>(b), 4)) throw std::runtime_error("short request file");
    return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
}

inline int32_t read_i32(std::istream & in) { return static_cast<int32_t>(read_u32(in)); }

inline std::vector<Request> read_requests(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open request file: " + path);
    char magic[8];
    if (!in.read(magic, 8) || std::string(magic, 8) != "T64RQ002") throw std::runtime_error("bad request magic");
    if (read_u32(in) != 2) throw std::runtime_error("unsupported request version");
    const uint32_t n = read_u32(in);
    if (!n || n > 10000000) throw std::runtime_error("invalid request sample count");
    std::vector<Request> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t id_n = read_u32(in), prompt_n = read_u32(in), rows_n = read_u32(in);
        if (!id_n || id_n > 4096 || !prompt_n || prompt_n > 100000 || !rows_n || rows_n > prompt_n)
            throw std::runtime_error("invalid request dimensions");
        Request r;
        r.sample_id.resize(id_n);
        if (!in.read(r.sample_id.data(), id_n)) throw std::runtime_error("short sample id");
        r.prompt_ids.resize(prompt_n);
        for (auto & t : r.prompt_ids) t = read_i32(in);
        r.rows.resize(rows_n);
        uint32_t previous = 0;
        for (uint32_t j = 0; j < rows_n; ++j) {
            auto & row = r.rows[j];
            row.prompt_position = read_u32(in);
            row.student_position = read_u32(in);
            row.gold_teacher_id = read_i32(in);
            row.gold_student_id = read_u32(in);
            if (row.prompt_position >= prompt_n || (j && row.prompt_position <= previous) || row.gold_teacher_id < 0)
                throw std::runtime_error("invalid or unordered cache row");
            previous = row.prompt_position;
        }
        out.push_back(std::move(r));
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing request bytes");
    return out;
}

inline void write_u16(std::ostream & out, uint16_t x) {
    const char b[2] = {char(x & 0xff), char((x >> 8) & 0xff)};
    out.write(b, 2);
}

inline void write_u32(std::ostream & out, uint32_t x) {
    const char b[4] = {char(x & 0xff), char((x >> 8) & 0xff), char((x >> 16) & 0xff), char((x >> 24) & 0xff)};
    out.write(b, 4);
}

inline void write_u64(std::ostream & out, uint64_t x) {
    for (int i = 0; i < 8; ++i) out.put(char((x >> (8 * i)) & 0xff));
}

inline void write_f32(std::ostream & out, float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    write_u32(out, bits);
}

} // namespace t64
