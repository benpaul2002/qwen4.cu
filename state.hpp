#pragma once

#include <cstddef>
#include <cstdint>

struct RunState {
    static constexpr int N_ATTN_LAYERS = 10;
    static constexpr int N_GDN_LAYERS = 30;
    static constexpr int VOCAB_SIZE = 248320;
    static constexpr size_t PLE_STAGING_SLOT = 8192;

    int max_seq = 0;

    uint8_t* vram_slab = nullptr;
    size_t slab_bytes = 0;

    float* k_cache = nullptr;
    float* v_cache = nullptr;
    float* gdn_S = nullptr;
    float* gdn_conv = nullptr;
    float* ple_conv = nullptr;
    size_t persistent_bytes = 0;

    float* x_hc = nullptr;
    float* hc_norm = nullptr;
    float* hc_mid = nullptr;
    float* sub_in = nullptr;
    float* sub_out = nullptr;

    float* qkv_gate = nullptr;
    float* conv_out = nullptr;
    float* k_cur = nullptr;
    float* v_cur = nullptr;
    float* attn_out = nullptr;
    float* beta_alpha = nullptr;
    float* g_decay = nullptr;
    float* beta = nullptr;

    float* router_logits = nullptr;
    int* top_ids = nullptr;
    float* top_weights = nullptr;
    float* moe_gate = nullptr;
    float* moe_up = nullptr;
    float* moe_act = nullptr;
    float* moe_exp_out = nullptr;

    float* ple_emb = nullptr;
    float* ple_k = nullptr;
    float* ple_v = nullptr;
    float* logits = nullptr;

    int* h_top_ids = nullptr;
    float* h_top_weights = nullptr;
    uint8_t* h_ple_staging = nullptr;

    bool init(int max_seq_len);
    void reset();
    void destroy();
};