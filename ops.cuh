#pragma once

#include <cuda_fp16.h>
#include <cstdint>

__global__ void rms_norm(const float* x, const float* w, float* y, int D, float eps);
__global__ void swiglu(const float* gate, const float* up, float* out, int N);
__global__ void rope(float* x, int head_dim, int rot_dim, int pos, float freq_base);
__global__ void attn_decode(const float* q, const float* k_cache, const float* v_cache, float* out, int n_heads, int n_kv_heads, int seq_len);
__global__ void gdn_step(const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, float* out);
__global__ void conv1d_silu(const float* x, const float* w, float* state, float* out, int C);
__global__ void moe_topk(const float* logits, int* top_ids, float* top_weights);