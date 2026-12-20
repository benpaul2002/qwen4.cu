#include "quant.cuh"

__device__ __constant__ int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__global__ void matmul_q8_0(const block_q8_0* W, const float* x, float* y, int K, int N) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if(row>=N) {
        return;
    }
    float sum = 0;
    int nb = K/32;
    for(int blocks=0; blocks<nb; blocks++) {
        float d = __half2float(W[row*nb + blocks].d);
        sum += d * W[row*nb + blocks].qs[lane] * x[blocks*32 + lane];
    }
    for(int offset=16; offset>0; offset/=2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if(lane==0) {
        y[row] = sum;
    }
}

__global__ void matmul_iq4_nl(const block_iq4_nl* W, const float* x, float* y, int K, int N) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if(row>=N) {
        return;
    }
    float sum = 0;
    int nb = K/32;
    for(int blocks=0; blocks<nb; blocks++) {
        float d = __half2float(W[row*nb + blocks].d);
        uint8_t byte = W[row*nb + blocks].qs[lane%16];
        if(lane<16) {
            byte &= 0x0F;
        }
        else byte >>= 4;
        sum += d * kvalues_iq4nl[byte] * x[blocks*32 + lane];
    }
    for(int offset=16; offset>0; offset/=2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if(lane==0) {
        y[row] = sum;
    }
}

__global__ void matmul_q4_0(const block_q4_0* W, const float* x, float* y, int K, int N) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if(row>=N) {
        return;
    }
    float sum = 0;
    int nb = K/32;
    for(int blocks=0; blocks<nb; blocks++) {
        float d = __half2float(W[row*nb + blocks].d);
        uint8_t byte = W[row*nb + blocks].qs[lane%16];
        if(lane<16) {
            byte &= 0x0F;
        }
        else byte >>= 4;
        sum += d * (int(byte) - 8) * x[blocks*32 + lane];
    }
    for(int offset=16; offset>0; offset/=2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if(lane==0) {
        y[row] = sum;
    }
}

__global__ void matmul_q6_k(const block_q6_k* W, const float* x, float* y, int K, int N) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if(row>=N) {
        return;
    }
    float sum = 0;
    int nb = K/256;
    int is = lane/16;
    for(int blocks=0; blocks<nb; blocks++) {
        const block_q6_k& blk = W[row*nb + blocks];
        float d = __half2float(blk.d);
        for(int half=0; half<2; half++) {
            const uint8_t* ql = blk.ql + half*64;
            const uint8_t* qh = blk.qh + half*32;
            const int8_t* sc = blk.scales + half*8;
            int base_x = blocks*256 + half*128;

            uint8_t ql0 = ql[lane];
            uint8_t ql1 = ql[lane + 32];
            uint8_t qhv = qh[lane];

            int q0 = ((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
            int q1 = ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
            int q2 = ((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
            int q3 = ((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;

            sum += d * sc[is + 0] * q0 * x[base_x + lane + 0];
            sum += d * sc[is + 2] * q1 * x[base_x + lane + 32];
            sum += d * sc[is + 4] * q2 * x[base_x + lane + 64];
            sum += d * sc[is + 6] * q3 * x[base_x + lane + 96];
        }
    }
    for(int offset=16; offset>0; offset/=2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if(lane==0) {
        y[row] = sum;
    }
}

__global__ void matmul_f32(const float* W, const float* x, float* y, int K, int N) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    float sum = 0;
    for(int i=lane; i<K; i+=32) {
        sum += W[(size_t)row * K + i] * x[i];
    }
    for(int offset=16; offset>0; offset/=2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if(lane==0) {
        y[row] = sum;
    }
}

__global__ void matmul_bf16(const uint16_t* W, const float* x, float* y, int K, int N) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    float sum = 0;
    for(int i=lane; i<K; i+=32) {
        float w = __uint_as_float((uint32_t)W[(size_t)row * K + i] << 16);
        sum += w * x[i];
    }
    for(int offset=16; offset>0; offset/=2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if(lane==0) {
        y[row] = sum;
    }
}

__global__ void dequant_q8_0_row(const block_q8_0* W, int row, float* out, int K, int repeat) {
    int blk = blockIdx.x;
    int lane = threadIdx.x;
    int nb = K/32;
    const block_q8_0& b = W[(size_t)row * nb + blk];
    float val = __half2float(b.d) * b.qs[lane];
    for(int r=0; r<repeat; r++) {
        out[r*K + blk*32 + lane] = val;
    }
}

__global__ void dequant_iq4_nl(const block_iq4_nl* src, float* out, int n_blocks) {
    int blk = blockIdx.x;
    int lane = threadIdx.x;
    if(blk>=n_blocks) {
        return;
    }
    float d = __half2float(src[blk].d);
    uint8_t byte = src[blk].qs[lane % 16];
    if(lane<16) {
        byte &= 0x0F;
    } 
    else {
        byte >>= 4;
    }
    out[blk*32 + lane] = d * kvalues_iq4nl[byte];
}
