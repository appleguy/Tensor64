// Post-cutover only, under the exclusive two-GPU diagnostic lease.
// CUDA kernel dereferences peer memory; driver-copy fallback cannot pass it.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr std::size_t words = 8 * 1024 * 1024;
constexpr std::size_t bytes = words * sizeof(std::uint32_t);
constexpr int samples = 8;
using clock_type = std::chrono::steady_clock;

void check(cudaError_t result, const char* operation) {
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    std::exit(1);  // Process exit releases process-local GPU allocations.
}
#define CHECK(call) check((call), #call)

std::string gpu_uuid(int device) {
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p, device));
    const auto* u = reinterpret_cast<const unsigned char*>(p.uuid.bytes);
    char id[41];
    std::snprintf(id, sizeof id,
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  unsigned(u[0]), unsigned(u[1]), unsigned(u[2]), unsigned(u[3]),
                  unsigned(u[4]), unsigned(u[5]), unsigned(u[6]), unsigned(u[7]),
                  unsigned(u[8]), unsigned(u[9]), unsigned(u[10]), unsigned(u[11]),
                  unsigned(u[12]), unsigned(u[13]), unsigned(u[14]), unsigned(u[15]));
    return id;
}

__global__ void peer_write(std::uint32_t* destination, const std::uint32_t* source,
                           std::uint32_t salt) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // Fixed launch geometry covers exactly words elements.
    destination[i] = source[i] ^ salt;
}

std::uint32_t pattern(std::size_t i, int src) {
    return std::uint32_t(i) * 0x9e3779b9u + (src ? 0x2468ace0u : 0x13579bdfu);
}

void verify(const std::vector<std::uint32_t>& got, int src, std::uint32_t salt) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != (pattern(i, src) ^ salt)) {
            std::fprintf(stderr, "data mismatch src=%d word=%zu\n", src, i);
            std::exit(1);
        }
    }
}

double gbps(clock_type::time_point start) {
    return (samples * bytes / 1e9) /
           std::chrono::duration<double>(clock_type::now() - start).count();
}

void measure(int src, int dst, bool capable, std::uint32_t* stage) {
    std::vector<std::uint32_t> host(words);
    for (std::size_t i = 0; i < words; ++i) host[i] = pattern(i, src);
    std::uint32_t *input = nullptr, *output = nullptr;
    CHECK(cudaSetDevice(src));
    CHECK(cudaMalloc(&input, bytes));
    CHECK(cudaMemcpy(input, host.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaSetDevice(dst));
    CHECK(cudaMalloc(&output, bytes));

    auto staged_copy = [&] {
        CHECK(cudaSetDevice(src));
        CHECK(cudaMemcpy(stage, input, bytes, cudaMemcpyDeviceToHost));
        CHECK(cudaSetDevice(dst));
        CHECK(cudaMemcpy(output, stage, bytes, cudaMemcpyHostToDevice));
    };
    staged_copy();
    auto start = clock_type::now();
    for (int i = 0; i < samples; ++i) staged_copy();
    const double staged = gbps(start);
    CHECK(cudaMemcpy(host.data(), output, bytes, cudaMemcpyDeviceToHost));
    verify(host, src, 0);
    std::printf("src=%d dst=%d host_staged_verified=1 payload_GBps=%.3f\n", src, dst, staged);
    if (capable) {
        CHECK(cudaSetDevice(src));
        CHECK(cudaDeviceEnablePeerAccess(dst, 0));
        constexpr std::uint32_t salt = 0xa3e5742fu;
        static_assert(words % 256 == 0);
        peer_write<<<words / 256, 256>>>(output, input, salt);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        start = clock_type::now();
        for (int i = 0; i < samples; ++i) {
            // Distinct final data ensures the timing loop wrote a new value.
            peer_write<<<words / 256, 256>>>(output, input, salt + i + 1);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaDeviceSynchronize());
        const double peer = gbps(start);
        CHECK(cudaSetDevice(dst));
        CHECK(cudaMemcpy(host.data(), output, bytes, cudaMemcpyDeviceToHost));
        verify(host, src, salt + samples);
        std::printf("src=%d dst=%d direct_peer_write_verified=1 payload_GBps=%.3f\n", src, dst, peer);
        CHECK(cudaSetDevice(src));
        CHECK(cudaDeviceDisablePeerAccess(dst));
    } else {
        std::printf("src=%d dst=%d direct_peer_write=unsupported\n", src, dst);
    }
    CHECK(cudaSetDevice(src));
    CHECK(cudaFree(input));
    CHECK(cudaSetDevice(dst));
    CHECK(cudaFree(output));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || !std::strcmp(argv[1], argv[2])) {
        std::fprintf(stderr, "usage: flux-peer-canary GPU-<uuid0> GPU-<uuid1>\n");
        return 64;
    }
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count != 2 || gpu_uuid(0) != argv[1] || gpu_uuid(1) != argv[2]) {
        std::fprintf(stderr, "exactly the two ordered leased GPU UUIDs must be visible\n");
        return 64;
    }
    int driver = 0, runtime = 0;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    std::printf("gpu0=%s gpu1=%s driver=%d runtime=%d bytes=%zu samples=%d\n",
                argv[1], argv[2], driver, runtime, bytes, samples);
    int forward = 0, reverse = 0;
    CHECK(cudaDeviceCanAccessPeer(&forward, 0, 1));
    CHECK(cudaDeviceCanAccessPeer(&reverse, 1, 0));
    std::printf("can_access_0_to_1=%d can_access_1_to_0=%d\n", forward, reverse);
    std::fflush(stdout);
    std::uint32_t* stage = nullptr;
    CHECK(cudaHostAlloc(&stage, bytes, cudaHostAllocPortable));
    measure(0, 1, forward != 0, stage);
    measure(1, 0, reverse != 0, stage);
    CHECK(cudaFreeHost(stage));
    return forward && reverse ? 0 : 2;
}
