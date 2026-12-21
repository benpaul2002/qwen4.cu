#include <cmath>
#include <cstring>
#include <iostream>
#include "engine.hpp"
#include "quant.cuh"
#include "ops.cuh"

static constexpr float EPS = 1e-6f;
static constexpr float ROPE_BASE = 10000000.0f;

void dispatch_matmul(GgmlType type, const void* W, const float* x, float* y, int K, int N, cudaStream_t stream) {
    switch(type) {
        case GgmlType::IQ4_NL : {
            matmul_iq4_nl<<<N, 32, 0, stream>>>((block_iq4_nl*)W, x, y, K, N);
            break;
        }
        case GgmlType::Q6_K : {
            matmul_q6_k<<<N, 32, 0, stream>>>((block_q6_k*)W, x, y, K, N);
            break;
        }
        case GgmlType::Q8_0 : {
            matmul_q8_0<<<N, 32, 0, stream>>>((block_q8_0*)W, x, y, K, N);
            break;
        }
        case GgmlType::Q4_0 : {
            matmul_q4_0<<<N, 32, 0, stream>>>((block_q4_0*)W, x, y, K, N);
            break;
        }
    }
}

void run_hc_mix(RunState& s, const float* w_norm, const void* w_down, const void* w_up, bool has_inject, bool is_bf16, cudaStream_t stream) {
    grouped_rms_norm<<<4, 32, 0, stream>>>(s.x_hc, w_norm, s.hc_norm, 2048, EPS);
    int n_out = has_inject ? 260 : 256;
    if(is_bf16) {
        matmul_bf16<<<n_out, 32, 0, stream>>>((uint16_t*)w_down, s.hc_norm, s.hc_mid, 8192, n_out);
    }
    else matmul_q8_0<<<n_out, 32, 0, stream>>>((block_q8_0*)w_down, s.hc_norm, s.hc_mid, 8192, n_out);
    hc_scale_silu<<<(n_out + 255) / 256, 256, 0, stream>>>(s.hc_mid, 256, n_out);
    if(is_bf16) {
        matmul_bf16<<<8192, 32, 0, stream>>>((uint16_t*)w_up, s.hc_mid, s.conv_out, 256, 8192);
    }
    else matmul_q8_0<<<8192, 32, 0, stream>>>((block_q8_0*)w_up, s.hc_mid, s.conv_out, 256, 8192);
    hc_gate_mean<<<2048 / 256, 256, 0, stream>>>(s.hc_norm, s.conv_out, s.sub_in);
}

bool Engine::init(const char* gguf_path, int max_seq, int cache_slots) {
    if(gguf.load(gguf_path, true) &&
    nvme.open(gguf_path) &&
    model.load(gguf) &&
    cache.init(cache_slots) &&
    state.init(max_seq) &&
    cudaStreamCreate(&stream) == cudaSuccess) {
        return true;
    }
    destroy();
    return false;
}

bool Engine::forward(const int32_t* tokens, int pos) {
    if(pos<0 || pos>=state.max_seq) {
        return false;
    }

    dequant_q8_0_row<<<2048 / 32, 32, 0, stream>>>((const block_q8_0*)model.token_embd, tokens[pos], state.x_hc, 2048, 4);

    uint32_t ple_rows[16];
    gguf.ple.compute_rows(tokens, pos, ple_rows);
    ReadReq reqs[16];
    for(int h=0; h<16; h++) {
        reqs[h].file_offset = model.ple_table_off + (uint64_t)ple_rows[h] * model.ple_row_bytes;
        reqs[h].size = model.ple_row_bytes;
        reqs[h].dst = state.h_ple_staging + h * RunState::PLE_STAGING_SLOT;
    }
    if(!nvme.read_batch(reqs, 16)) {
        return false;
    }

    uint8_t ple_packed[16 * 72];
    for(int h=0; h<16; h++) {
        memcpy(ple_packed + h * 72, (uint8_t*)reqs[h].dst + reqs[h].lead_offset, 72);
    }
    cudaMemcpy(state.ple_v, ple_packed, sizeof(ple_packed), cudaMemcpyHostToDevice);
    dequant_iq4_nl<<<64, 32, 0, stream>>>((const block_iq4_nl*)state.ple_v, state.ple_emb, 64);

    int attn_idx = 0;
    int gdn_idx = 0;
    for(int l=0; l<model.N_LAYERS; l++) {
        const LayerWeights& L = model.layers[l];

        if(l==1) {
            matmul_q8_0<<<8192, 32, 0, stream>>>((block_q8_0*)model.ple.key, state.ple_emb, state.ple_k, 2048, 8192);
            matmul_q8_0<<<2048, 32, 0, stream>>>((block_q8_0*)model.ple.value, state.ple_emb, state.ple_v, 2048, 2048);
            grouped_rms_norm<<<4, 32, 0, stream>>>(state.ple_k, model.ple.norm_key, state.ple_k, 2048, EPS);
            grouped_rms_norm<<<4, 32, 0, stream>>>(state.x_hc, model.ple.norm_query, state.hc_norm, 2048, EPS);
            ple_gate_value<<<4, 32, 0, stream>>>(state.ple_k, state.hc_norm, state.ple_v, state.conv_out);
            grouped_rms_norm<<<4, 32, 0, stream>>>(state.conv_out, model.ple.norm_conv, state.ple_k, 2048, EPS);
            ple_conv1d_silu_add<<<8192 / 256, 256, 0, stream>>>(state.ple_k, (__half*)model.ple.conv1d, state.ple_conv, state.conv_out, state.x_hc, 8192);
        }

        run_hc_mix(state, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true, false, stream);

        if(L.is_attn) {
            matmul_q8_0<<<8192, 32, 0, stream>>>((block_q8_0*)L.attn_q, state.sub_in, state.qkv_gate, 2048, 8192);
            matmul_q8_0<<<512, 32, 0, stream>>>((block_q8_0*)L.attn_k, state.sub_in, state.k_cur, 2048, 512);
            matmul_q8_0<<<512, 32, 0, stream>>>((block_q8_0*)L.attn_v, state.sub_in, state.v_cur, 2048, 512);
            attn_split_q_gate<<<4096/256, 256, 0, stream>>>(state.qkv_gate, state.conv_out, state.conv_out + 4096);
	        rms_norm<<<16, 32, 0, stream>>>(state.conv_out, L.attn_q_norm, state.conv_out, 256, EPS);
            rms_norm<<<2, 32, 0, stream>>>(state.k_cur, L.attn_k_norm, state.k_cur, 256, EPS);
	        rope<<<16, 32, 0, stream>>>(state.conv_out, 256, 64, pos, ROPE_BASE);
	        rope<<<2, 32, 0, stream>>>(state.k_cur, 256, 64, pos, ROPE_BASE);
            float* kc = state.k_cache + (size_t)attn_idx * state.max_seq * 512;
            float* vc = state.v_cache + (size_t)attn_idx * state.max_seq * 512;
            cudaMemcpyAsync(kc + (size_t)pos*512, state.k_cur, 512*sizeof(float), cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(vc + (size_t)pos*512, state.v_cur, 512*sizeof(float), cudaMemcpyDeviceToDevice, stream);
            attn_decode<<<16, 32, 0, stream>>>(state.conv_out, kc, vc, state.attn_out, 16, 2, pos + 1);
	        mul_sigmoid<<<4096 / 256, 256, 0, stream>>>(state.attn_out, state.conv_out + 4096, 4096);
	        matmul_q8_0<<<2048, 32, 0, stream>>>((const block_q8_0*)L.attn_output, state.attn_out, state.sub_out, 4096, 2048);
	        attn_idx++;
        }
        else {
            matmul_q8_0<<<12288, 32, 0, stream>>>((block_q8_0*)L.attn_qkv_gate, state.sub_in, state.qkv_gate, 2048, 12288);
            matmul_f32<<<64, 32, 0, stream>>>(L.ssm_beta_alpha, state.sub_in, state.beta_alpha, 2048, 64);
	        gdn_gates<<<1, 32, 0, stream>>>(state.beta_alpha, L.ssm_a, L.ssm_dt_bias, state.g_decay, state.beta);
	        float* conv_st = state.gdn_conv + (size_t)gdn_idx * 3 * 8192;
	        conv1d_silu<<<8192 / 256, 256, 0, stream>>>(state.qkv_gate, L.ssm_conv1d, conv_st, state.conv_out, 8192);
	        l2_norm_heads<<<16, 32, 0, stream>>>(state.conv_out, 128, 1.0f / sqrtf(128.0f), EPS);
	        l2_norm_heads<<<16, 32, 0, stream>>>(state.conv_out + 2048, 128, 1.0f, EPS);
	        float* S = state.gdn_S + (size_t)gdn_idx * 32 * 128 * 128;
            gdn_step<<<dim3(128, 32), 32, 0, stream>>>(state.conv_out, state.conv_out + 2048, state.conv_out + 4096, state.g_decay, state.beta, S, state.attn_out);
	        rms_norm_gated_sigmoid<<<32, 32, 0, stream>>>(state.attn_out, L.ssm_norm, state.qkv_gate + 8192, state.attn_out, 128, EPS);
	        matmul_q8_0<<<2048, 32, 0, stream>>>((block_q8_0*)L.ssm_out, state.attn_out, state.sub_out, 4096, 2048);
	        gdn_idx++;
        }

        hc_combine<<<8192 / 256, 256, 0, stream>>>(state.x_hc, state.sub_out, state.hc_mid + 256);

        run_hc_mix(state, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true, false, stream);
        matmul_f32<<<256, 32, 0, stream>>>(L.ffn_gate_inp, state.sub_in, state.router_logits, 2048, 256);
        moe_topk<<<1, 32, 0, stream>>>(state.router_logits, state.top_ids, state.top_weights);
        cudaMemcpyAsync(state.h_top_ids, state.top_ids, 8*sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(state.h_top_weights, state.top_weights, 8*sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        ExpertPtrs exps[8];
        if(!cache.fetch_experts(l, L.exp_meta, state.h_top_ids, 8, nvme, stream, exps)) {
            return false;
        }
        cudaMemsetAsync(state.sub_out, 0, 2048 * sizeof(float), stream);
        for(int k=0; k<8; k++) {
            dispatch_matmul(L.exp_gate_type, exps[k].gate, state.sub_in, state.moe_gate, 2048, 512, stream);
            dispatch_matmul(L.exp_up_type, exps[k].up, state.sub_in, state.moe_up, 2048, 512, stream);
            swiglu<<<512 / 256, 256, 0, stream>>>(state.moe_gate, state.moe_up, state.moe_act, 512);
            dispatch_matmul(L.exp_down_type, exps[k].down, state.moe_act, state.moe_exp_out, 512, 2048, stream);
            vec_add_scaled<<<2048 / 256, 256, 0, stream>>>(state.sub_out, state.moe_exp_out, state.h_top_weights[k], 2048);
        }
        matmul_q8_0<<<512, 32, 0, stream>>>((const block_q8_0*)L.ffn_gate_shexp, state.sub_in, state.moe_gate, 2048, 512);
        matmul_q8_0<<<512, 32, 0, stream>>>((const block_q8_0*)L.ffn_up_shexp, state.sub_in, state.moe_up, 2048, 512);
        swiglu<<<512 / 256, 256, 0, stream>>>(state.moe_gate, state.moe_up, state.moe_act, 512);
        matmul_q8_0<<<2048, 32, 0, stream>>>((const block_q8_0*)L.ffn_down_shexp, state.moe_act, state.moe_exp_out, 512, 2048);
        matmul_f32<<<1, 32, 0, stream>>>(L.ffn_gate_inp_shexp, state.sub_in, state.router_logits, 2048, 1);
        vec_add_sigmoid_gate<<<2048 / 256, 256, 0, stream>>>(state.sub_out, state.moe_exp_out, state.router_logits, 2048);
        hc_combine<<<8192 / 256, 256, 0, stream>>>(state.x_hc, state.sub_out, state.hc_mid + 256);
    }

    run_hc_mix(state, model.output_hc_norm, model.output_hc_down, model.output_hc_up, false, true, stream);
    matmul_q8_0<<<RunState::VOCAB_SIZE, 32, 0, stream>>>((const block_q8_0*)model.output, state.sub_in, state.logits, 2048,
    RunState::VOCAB_SIZE);
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

void Engine::destroy() {
    if(stream!=nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
    }
    state.destroy();
    cache.destroy();
    model.destroy();
    nvme.close();
}

void Engine::reset() {
    state.reset();
}
