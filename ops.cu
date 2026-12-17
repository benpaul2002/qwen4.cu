#include "ops.cuh"

__global__ void rms_norm(const float* x, const float* w, float* y, int D, float eps) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    const float* x_row = x + row*D;
    float* y_row = y + row*D;

    float sum_sq = 0;
    for(int i=lane; i<D; i+=32) {
        sum_sq += x_row[i] * x_row[i];
    }
    for(int offset=16; offset>0; offset/=2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    float scale = 0.0f;
    if(lane==0) {
        scale = rsqrtf(sum_sq/D + eps);
    }
    scale = __shfl_sync(0xffffffff, scale, 0);
    for(int i=lane; i<D; i+=32) {
        y_row[i] = x_row[i] * scale * w[i]; 
    }
}

__global__ void swiglu(const float* gate, const float* up, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i>=N) {
        return;
    }
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void rope(float* x, int head_dim, int rot_dim, int pos, float freq_base) {
    int head = blockIdx.x;
    int i = threadIdx.x;
    int half = rot_dim/2;
    if(i>=half) {
        return;
    }
    float* h = x + head*head_dim;
    float angle = pos / powf(freq_base, (2.0f * i) / rot_dim);
    float c = cosf(angle);
    float s = sinf(angle);
    float x0 = h[i]; 
    float x1 = h[i + half];
    h[i] = x0*c - x1*s;
    h[i+half] = x0*s + x1*c;
}