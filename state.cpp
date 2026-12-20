#include <cuda_runtime.h>
#include <type_traits>
#include <cstdlib>
#include "state.hpp"

bool RunState::init(int max_seq_len) {
    max_seq = max_seq_len;
    size_t cursor = 0;
    auto place = [&](auto*& ptr, size_t count) {
        size_t bytes = count * sizeof(*ptr);
        if(vram_slab) {
            ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(vram_slab + cursor);
        }
        cursor += (bytes + 255) & ~255ULL;
    };
    auto layout = [&]() {
        cursor = 0;
        place(k_cache, (size_t)N_ATTN_LAYERS * max_seq * 2 * 256);
        place(v_cache, (size_t)N_ATTN_LAYERS * max_seq * 2 * 256);
        place(gdn_S, (size_t)N_GDN_LAYERS * 32 * 128 * 128);
        place(gdn_conv, (size_t)N_GDN_LAYERS * 3 * 8192);
        place(ple_conv, 3 * 8192);
        persistent_bytes = cursor;

        place(x_hc, 8192);
        place(hc_norm, 8192);
        place(hc_mid, 260);
        place(sub_in, 2048);
        place(sub_out, 2048);

        place(qkv_gate, 12288);
        place(conv_out, 8192);
        place(k_cur, 512);
        place(v_cur, 512);
        place(attn_out, 4096);
        place(beta_alpha, 64);
        place(g_decay, 32);
        place(beta, 32);

        place(router_logits, 256);
        place(top_ids, 8);
        place(top_weights, 8);
        place(moe_gate, 512);
        place(moe_up, 512);
        place(moe_act, 512);
        place(moe_exp_out, 2048);

        place(ple_emb, 2048);
        place(ple_k, 8192);
        place(ple_v, 2048);
        place(logits, VOCAB_SIZE);
    };
    layout();
    slab_bytes = cursor;
    if(cudaMalloc(&vram_slab, slab_bytes) != cudaSuccess) {
        return false;
    }
    layout();

    if(cudaHostAlloc(&h_top_ids, 8*sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
        destroy();
        return false;
    }
    if(cudaHostAlloc(&h_top_weights, 8*sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        destroy();
        return false;
    }
    if(posix_memalign((void**)&h_ple_staging, 4096, 16 * PLE_STAGING_SLOT) != 0) {
        destroy();
        return false;
    }
    if(cudaHostRegister(h_ple_staging, 16 * PLE_STAGING_SLOT, cudaHostRegisterDefault) != cudaSuccess) {
        free(h_ple_staging);
        h_ple_staging = nullptr;
        destroy();
        return false;
    }

    reset();
    return true;
}

void RunState::reset() {
    if(vram_slab) {
        cudaMemset(vram_slab, 0, persistent_bytes);
    }
}

void RunState::destroy() {
    if(vram_slab) {
        cudaFree(vram_slab);
        vram_slab = nullptr;
    }
    if(h_top_ids) {
        cudaFreeHost(h_top_ids);
        h_top_ids = nullptr;
    }
    if(h_top_weights) {
        cudaFreeHost(h_top_weights);
        h_top_weights = nullptr;
    }
    if(h_ple_staging) {
        cudaHostUnregister(h_ple_staging);
        free(h_ple_staging);
        h_ple_staging = nullptr;
    }
}
