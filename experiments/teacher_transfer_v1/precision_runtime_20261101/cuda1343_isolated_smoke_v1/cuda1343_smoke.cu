// CUDA 13.4.3 isolated smoke fixture. Default execution makes zero GPU calls.
// The optional --device path must run only under a fresh admitted GPU1 lease.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstring>
#include <cmath>

__global__ void t64_sm89_bf16_to_fp8(const __nv_bfloat16* input, __nv_fp8_e4m3* output) {
    output[0] = __nv_fp8_e4m3(__bfloat162float(input[0]));
}
static int device_test() {
    cudaError_t e = cudaSetDevice(0);
    if (e != cudaSuccess) { std::fprintf(stderr, "cudaSetDevice failed: %s\n", cudaGetErrorString(e)); return 2; }
    cudaDeviceProp prop{};
    e = cudaGetDeviceProperties(&prop, 0);
    if (e != cudaSuccess || prop.major != 8 || prop.minor != 9) {
        std::fprintf(stderr, "expected SM89, got %d.%d (%s)\n", prop.major, prop.minor, cudaGetErrorString(e));
        return 3;
    }
    cublasHandle_t handle{};
    cublasStatus_t cs = cublasCreate(&handle);
    if (cs != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cuBLAS handle failed: %d\n", (int)cs); return 4; }
    int v=0;
    cs = cublasGetVersion(handle, &v);
    cublasDestroy(handle);
    if (cs != CUBLAS_STATUS_SUCCESS) { return 5; }
    __nv_bfloat16* input=nullptr;
    __nv_fp8_e4m3* output=nullptr;
    if (cudaMalloc((void**)&input,sizeof(*input)) != cudaSuccess) { return 6; }
    if (cudaMalloc((void**)&output,sizeof(*output)) != cudaSuccess) { cudaFree(input); return 7; }
    const __nv_bfloat16 host_input=__float2bfloat16(1.5f);
    cudaMemcpy(input,&host_input,sizeof(host_input),cudaMemcpyHostToDevice);
    t64_sm89_bf16_to_fp8<<<1,1>>>(input,output);
    e=cudaDeviceSynchronize();
    __nv_fp8_e4m3 host_output{};
    if(e==cudaSuccess) e=cudaMemcpy(&host_output,output,sizeof(host_output),cudaMemcpyDeviceToHost);
    cudaFree(output); cudaFree(input);
    if(e != cudaSuccess) { std::fprintf(stderr,"CUDA execution failed: %s\n",cudaGetErrorString(e)); return 8; }
    float got=(float)host_output;
    std::printf("SM%d%d cuBLAS=%d BF16->FP8: %.6f\n",prop.major,prop.minor,v,(double)got);
    return std::fabs(got-1.5f)<0.0001f ? 0 : 9;
}
int main(int argc, char** argv) {
    if (argc==2 && std::strcmp(argv[1],"--device")==0) return device_test();
    if (argc!=1) { std::fprintf(stderr,"usage: cuda1343_smoke.exe [--device]\n"); return 1; }
    std::puts("host-only CUDA 13.4.3 nvcc+MSVC compile/link smoke; no GPU calls");
    return 0;
}
