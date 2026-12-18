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

__global__ void attn_decode(const float* q, const float* k_cache, const float* v_cache, float* out, int n_heads, int n_kv_heads, int seq_len) {
    int q_head = blockIdx.x;
    int lane = threadIdx.x;
    int kv_head = q_head / (n_heads/n_kv_heads);

    float q_reg[8]; 
    float acc[8] = {0};
    for(int i=0; i<8; i++)  {
        q_reg[i] = q[q_head*256 + lane + i*32];
    }
    float max_score = -1e30f;
    float sum_exp = 0.0f;

    for(int t=0; t<seq_len; t++) {
        const float* kt = k_cache + (t*n_kv_heads + kv_head) * 256;
        const float* vt = v_cache + (t*n_kv_heads + kv_head) * 256;
        float dot = 0;
        for(int i=0; i<8; i++) {
            dot += q_reg[i] * kt[lane + i*32];
        }
        for(int offset=16; offset>0; offset/=2) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if(lane==0) {
            dot *= 1.0f / 16.0f;
        }
        float score = __shfl_sync(0xffffffff, dot, 0);
        float new_max = fmaxf(max_score, score);
        float rescale = expf(max_score - new_max);
        float weight = expf(score - new_max);
        sum_exp = sum_exp * rescale + weight;
        max_score = new_max;
        for(int i=0; i<8; i++) {
            acc[i] = acc[i]*rescale + weight * vt[lane + i*32];
        }
    }

    for(int i=0; i<8; i++) {
        out[q_head*256 + lane + i*32] = acc[i]/sum_exp;
    }
}

__global__ void gdn_step(const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, float* out) {
    int j = blockIdx.x;
    int h = blockIdx.y;
    int qk_h = h/2;
    int lane = threadIdx.x;

    float* S_row = S + (h*128 + j) * 128;
    const float* k_head = k + qk_h*128; 
    const float* q_head = q + qk_h*128;

    float s_reg[4], k_reg[4], q_reg[4];
    float v_pred = 0;

    for(int i=0; i<4; i++) {
        int idx = lane + i*32;
        s_reg[i] = S_row[idx] * g[h];
        k_reg[i] = k_head[idx];
        q_reg[i] = q_head[idx];
        v_pred += s_reg[i] * k_reg[i];
    }
    for(int offset=16; offset>0; offset/=2) {
        v_pred += __shfl_down_sync(0xffffffff, v_pred, offset);
    }
    v_pred = __shfl_sync(0xffffffff, v_pred, 0);
    
    float delta = beta[h] * (v[h*128 + j] - v_pred);

    float out_val = 0;
    for(int i=0; i<4; i++) {
        s_reg[i] += delta * k_reg[i];
        S_row[lane + i*32] = s_reg[i];
        out_val += s_reg[i] * q_reg[i];
    }
    for(int offset=16; offset>0; offset/=2) {
        out_val += __shfl_down_sync(0xffffffff, out_val, offset);
    }
    if(lane==0) {
        out[h*128 + j] = out_val;
    }
}

__global__ void conv1d_silu(const float* x, const float* w, float* state, float* out, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if(c>=C) {
        return;
    }
    float s0 = state[c];
    float s1 = state[C + c];
    float s2 = state[2*C + c];
    float cur = x[c];
    state[c] = s1;
    state[C + c] = s2;
    state[2*C + c] = cur;
    float val = s0 * w[c*4 + 0] + s1 * w[c*4 + 1] + s2 * w[c*4 + 2] + cur * w[c*4 + 3];
    out[c] = val / (1.0f + expf(-val));
}

__global__ void moe_topk(const float* logits, int* top_ids, float* top_weights) {
    int i = blockIdx.x;
    int lane = threadIdx.x;
    float vals[8];
    for(int m=0; m<8; m++) {
        vals[m] = logits[lane + m*32];
    }
    for(int k=0; k<8; k++) {
        float best_v = -1e30f;
        int best_i = -1;
        for(int m=0; m<8; m++) {
            if(best_v < vals[m]) {
                best_v = vals[m];
                best_i = lane + m*32;
            }
        }
        for(int offset=16; offset>0; offset/=2) {
            float ov = __shfl_down_sync(0xffffffff, best_v, offset);
            int oi = __shfl_down_sync(0xffffffff, best_i, offset);
            if(ov>best_v) {
                best_v = ov;
                best_i = oi;
            }
        }
        if(lane==0) {
            top_ids[k] = best_i; 
            top_weights[k] = best_v;
        }
        int winner = __shfl_sync(0xffffffff, best_i, 0);
        if(winner%32==lane) {
            vals[winner/32] = -1e30f;
        }
    }
    if(lane==0) {
        float max_v = top_weights[0];
        float sum = 0.0f;
        for(int k=0; k<8; k++) {
            top_weights[k] = expf(top_weights[k] - max_v);
            sum += top_weights[k];
        }
        for(int k=0; k<8; k++) {
            top_weights[k] /= sum;
        }
    }
}
