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

bool ExpertCache::fetch_experts(int layer, const LayerExpMeta& meta, const int* expert_ids, int n_experts, NvmeReader& nvme, cudaStream_t stream, ExpertPtrs* out_ptrs) {
    uint64_t protected_tick = tick;
    ReadReq reqs[24]; 
    int n_reqs = 0;
    int miss_slot[8]; 
    int n_misses = 0;

    for(int k=0; k<n_experts; k++) {
        int eid = expert_ids[k];
        int key = layer*256 + eid;
        int slot = key_to_slot[key];
        if(slot>=0) {
            hits++;
            slot_tick[slot] = tick++;
        }
        else {
            misses++;
            slot = pick_victim(protected_tick);
            if(slot<0) {
                return false;
            }
            if(slot_key[slot]>=0) {
                key_to_slot[slot_key[slot]] = -1;
            }
            slot_key[slot] = key; 
            key_to_slot[key] = slot; 
            slot_tick[slot] = tick++;
            ReadReq gate, up, down;
            gate.file_offset = meta.gate_off + (uint64_t)eid * meta.gate_bytes;
            gate.size = meta.gate_bytes;
            gate.dst = staging + n_reqs*staging_slot_bytes;
            reqs[n_reqs++] = gate;
            up.file_offset = meta.up_off + (uint64_t)eid * meta.up_bytes;
            up.size = meta.up_bytes;
            up.dst = staging + n_reqs*staging_slot_bytes;
            reqs[n_reqs++] = up;
            down.file_offset = meta.down_off + (uint64_t)eid * meta.down_bytes;
            down.size = meta.down_bytes;
            down.dst = staging + n_reqs*staging_slot_bytes;
            reqs[n_reqs++] = down;
            miss_slot[n_misses++] = slot;
        }
        uint8_t* base = vram_slab + (size_t)slot * SLOT_BYTES;
        out_ptrs[k].gate = base;
        out_ptrs[k].up = base + meta.gate_bytes;
        out_ptrs[k].down = base + meta.gate_bytes + meta.up_bytes;
    }

    if(n_misses==0) {
        return true;
    }
    if(!nvme.read_batch(reqs, n_reqs)) {
        return false;
    }

    for(int m=0; m<n_misses; m++) {
        ReadReq gate = reqs[m*3], up = reqs[m*3+1], down = reqs[m*3+2];
        uint8_t* base = vram_slab + (size_t)miss_slot[m] * SLOT_BYTES;
        cudaMemcpyAsync(base, (uint8_t*)gate.dst + gate.lead_offset, gate.size, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(base + meta.gate_bytes, (uint8_t*)up.dst + up.lead_offset, up.size, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(base + meta.gate_bytes + meta.up_bytes, (uint8_t*)down.dst + down.lead_offset, down.size, cudaMemcpyHostToDevice, stream);
    }
    cudaStreamSynchronize(stream);
    return true;
}
