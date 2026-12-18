#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include "cache.hpp"

using namespace std;

bool ExpertCache::init(int n_slots) {
    num_slots = n_slots;
    for(int i=0; i<MAX_EXPERTS; i++) {
        key_to_slot[i] = -1;
    }
    slot_key = vector<int> (n_slots, -1);
    slot_tick = vector<uint64_t> (n_slots, 0);

    if(cudaMalloc(&vram_slab, (size_t)n_slots * SLOT_BYTES) != cudaSuccess) {
        cerr<<"Couldn't allocate GPU memory"<<endl;
        return false;
    }

    staging_slot_bytes = 1088 * 1024 + 8192;
    if(cudaHostAlloc(&staging, 24*staging_slot_bytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaFree(vram_slab);
        cerr<<"Couldn't allocate GPU memory"<<endl;
        return false;
    }

    return true;
}

void ExpertCache::destroy() {
    if(vram_slab!=nullptr) {
        cudaFree(vram_slab);
        vram_slab = nullptr;
    }
    if(staging!=nullptr) {
        cudaFreeHost(staging);
        staging = nullptr;
    }
}

int ExpertCache::pick_victim(uint64_t min_protected_tick) {
    int best_slot = -1;
    uint64_t best_tick = UINT64_MAX;
    for(int i=0; i<num_slots; i++) {
        if(slot_tick[i] >= min_protected_tick) {
            continue;
        }
        if(slot_tick[i]<best_tick) {
            best_tick = slot_tick[i];
            best_slot = i;
        }
    }
    return best_slot;
}
