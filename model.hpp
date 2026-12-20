#pragma once

#include <cstddef>
#include <cstdint>
#include "gguf.hpp"
#include "cache.hpp"

struct PleWeights {
    void* key;
    void* value;
    float* norm_key;
    float* norm_query;
    float* norm_conv;
    void* conv1d;
};

struct LayerWeights {
    bool is_attn = false;

    float* hc_attn_norm;
    void* hc_attn_down_inject;
    void* hc_attn_up;
    float* hc_ffn_norm;
    void* hc_ffn_down_inject;
    void* hc_ffn_up;

    void* attn_q;
    void* attn_k;
    void* attn_v;
    float* attn_q_norm;
    float* attn_k_norm;
    void* attn_output;

    void* attn_qkv_gate;
    float* ssm_conv1d;
    float* ssm_beta_alpha;
    float* ssm_a;
    float* ssm_dt_bias;
    float* ssm_norm;
    void* ssm_out;

    float* ffn_gate_inp;
    float* ffn_gate_inp_shexp;
    void* ffn_gate_shexp;
    void* ffn_up_shexp;
    void* ffn_down_shexp;

    LayerExpMeta exp_meta{};
    GgmlType exp_gate_type = GgmlType::IQ4_NL;
    GgmlType exp_up_type = GgmlType::IQ4_NL;
    GgmlType exp_down_type = GgmlType::IQ4_NL;
};

struct Model {
    static constexpr int N_LAYERS = 40;

    uint8_t* vram_slab = nullptr;
    size_t slab_bytes = 0;

    void* token_embd = nullptr;
    void* output = nullptr;
    float* output_hc_norm = nullptr;
    void* output_hc_down = nullptr;
    void* output_hc_up = nullptr;

    PleWeights ple{};
    uint64_t ple_table_off = 0;
    size_t ple_row_bytes = 0;

    LayerWeights layers[N_LAYERS];

    bool load(const GgufFile& gguf);
    void destroy();
};