#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

enum class GgmlType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20,
    IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26,
    I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
};

const char* ggml_type_name(GgmlType t);
size_t ggml_block_size(GgmlType t);
size_t ggml_type_size(GgmlType t);

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;

    uint64_t nelements() const { return dims[0] * dims[1] * dims[2] * dims[3]; }
};

struct PleConfig {
    int32_t  eos_token_id = 248044;
    uint64_t layer_multipliers[3] = {};
    uint32_t head_offsets[16] = {};
    uint32_t head_vocab_sizes[16] = {};

    void compute_rows(const int32_t* tokens, int pos, uint32_t out_rows[16]) const {
        int64_t ctx[3];
        ctx[0] = tokens[pos];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int32_t t = (cut || pos - s < 0) ? -1 : tokens[pos - s];
            cut = cut || t < 0 || t == eos_token_id;
            ctx[s] = cut ? eos_token_id : t;
        }
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * layer_multipliers[0];
            for (int j = 1; j < n; ++j)
                mixed ^= static_cast<uint64_t>(ctx[j]) * layer_multipliers[j];
            int base = (n - 2) * 8;
            for (int g = 0; g < 8; ++g) {
                int h = base + g;
                out_rows[h] = static_cast<uint32_t>(mixed % head_vocab_sizes[h] + head_offsets[h]);
            }
        }
    }
};

struct VocabData {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int32_t> token_types;
    int32_t eos_id = 248046;
    int32_t pad_id = 248044;
};

struct GgufFile {
    std::string path;
    uint32_t version = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
    uint64_t file_size = 0;

    PleConfig ple;
    VocabData vocab;

    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> tensor_map;

    bool load(const std::string& filepath, bool load_vocab = true);
    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& require(const std::string& name) const;
};
