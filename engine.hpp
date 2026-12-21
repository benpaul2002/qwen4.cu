#pragma once
    
#include <cstdint>
#include <cuda_runtime.h>
#include "gguf.hpp"
#include "nvme.hpp"
#include "cache.hpp"
#include "model.hpp"
#include "state.hpp"

struct Engine {
    GgufFile gguf;
    NvmeReader nvme;
    Model model;
    ExpertCache cache;
    RunState state;
    cudaStream_t stream = nullptr;

    bool init(const char* gguf_path, int max_seq = 4096, int cache_slots = 1100);
    void destroy();
    void reset();
    bool forward(const int32_t* tokens, int pos);
};
