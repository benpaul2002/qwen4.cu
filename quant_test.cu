#include <cuda_fp16.h>
#include <cstdint>
#include <iostream>
#include <vector>

#pragma pack(push, 1)
struct block_q8_0 {
    __half d;
    int8_t qs[32];
};
#pragma pack(pop)

__global__ void matmul_q8_0(const block_q8_0* W, const float* x, float* y, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if(row>=N) {
        return;
    }
    float sum = 0;
    int nb = K/32;
    float d = __half2float(W[0].d);
    for(int blocks=0; blocks<nb; blocks++) {
        for(int i=0; i<32; i++) {
            sum += d * W[row*nb + blocks].qs[i] * x[blocks*32 + i];
        }
    }
    y[row] = sum;
}

int main() {
    const int N = 4;
    const int K = 64;
    block_q8_0 W[N*K/32];
    __half d = __float2half(0.5f);
    for(int i=0; i<N; i++) {
        for(int j=0; j<K; j++) {
            int idx = i*2 + j/32;
            W[idx].d = d;
            W[idx].qs[j%32] = i+1;
        }
    }
    float x[K];
    for(int j=0; j<K; j++) {
        x[j] = 1.0f;
    }
    float y[N];
    
    block_q8_0* d_W;
    float* d_x;
    float* d_y;
    cudaMalloc(&d_W, sizeof(W));
    cudaMalloc(&d_x, sizeof(x));
    cudaMalloc(&d_y, sizeof(y));

    cudaMemcpy(d_W, W, sizeof(W), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, sizeof(x), cudaMemcpyHostToDevice);

    matmul_q8_0<<<1, N>>>(d_W, d_x, d_y, K, N);

    cudaMemcpy(y, d_y, sizeof(y), cudaMemcpyDeviceToHost);

    for(int i=0; i<N; i++) {
        std::cout<<y[i]<<std::endl;
    }
    cudaFree(d_W);
    cudaFree(d_x);
    cudaFree(d_y);
}
