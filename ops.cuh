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
__global__ void grouped_rms_norm(const float* x, const float* w, float* y, int D, float eps);
__global__ void hc_scale_silu(float* x, int n_lo, int n_total);
__global__ void hc_gate_mean(const float* xn, const float* gate, float* out);
__global__ void hc_combine(float* x_hc, const float* block_out, const float* inject);
__global__ void attn_split_q_gate(const float* q_full, float* q_out, float* gate_out);
__global__ void mul_sigmoid(float* x, const float* gate, int N);
__global__ void vec_add_scaled(float* dst, const float* src, float w, int N);
__global__ void vec_add_sigmoid_gate(float* dst, const float* src, const float* gate_scalar, int N);
__global__ void gdn_gates(const float* ba, const float* ssm_a, const float* dt_bias, float* g_decay, float* beta);
__global__ void l2_norm_heads(float* x, int D, float scale, float eps);
__global__ void rms_norm_gated_sigmoid(const float* x, const float* w, const float* z, float* y, int D, float eps);
__global__ void ple_gate_value(const float* key, const float* query, const float* value, float* gated);
__global__ void ple_conv1d_silu_add(const float* x, const __half* w, float* state, const float* gated, float* x_hc, int C);