#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#pragma pack(push, 1)
struct block_q8_0 {
    __half d;
    int8_t qs[32];
};

struct block_iq4_nl {
    __half d;
    uint8_t qs[16];
};

struct block_q4_0 {
    __half d;
    uint8_t qs[16];
};

struct block_q6_k {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    __half  d;
};
#pragma pack(pop)

__global__ void matmul_q8_0(const block_q8_0* W, const float* x, float* y, int K, int N);
__global__ void matmul_iq4_nl(const block_iq4_nl* W, const float* x, float* y, int K, int N);
__global__ void matmul_q4_0(const block_q4_0* W, const float* x, float* y, int K, int N);
__global__ void matmul_q6_k(const block_q6_k* W, const float* x, float* y, int K, int N);
__global__ void matmul_f32(const float* W, const float* x, float* y, int K, int N);
__global__ void matmul_bf16(const uint16_t* W, const float* x, float* y, int K, int N);
__global__ void dequant_q8_0_row(const block_q8_0* W, int row, float* out, int K, int repeat);
__global__ void dequant_iq4_nl(const block_iq4_nl* src, float* out, int n_blocks);

