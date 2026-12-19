#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include "nvme.hpp"

struct ExpertPtrs {
    void* gate;
    void* up;
    void* down;
};

struct LayerExpMeta {
    uint64_t gate_off, up_off, down_off;
    size_t gate_bytes, up_bytes, down_bytes;
};

struct ExpertCache {
    static constexpr int MAX_EXPERTS = 41 * 256;
    static constexpr size_t SLOT_BYTES = 3016 * 1024;

    uint8_t* vram_slab = nullptr;
    uint8_t* staging = nullptr;
    size_t staging_slot_bytes = 0;

    int num_slots = 0;
    uint64_t tick = 1;

    int key_to_slot[MAX_EXPERTS];
    std::vector<int> slot_key;
    std::vector<uint64_t> slot_tick;

    uint64_t hits = 0;
    uint64_t misses = 0;

    bool init(int n_slots);
    void destroy();
    int pick_victim(uint64_t min_protected_tick);
    bool fetch_experts(int layer, const LayerExpMeta& meta, const int* expert_ids, int n_experts, NvmeReader& nvme, cudaStream_t stream, ExpertPtrs* out_ptrs);
};

