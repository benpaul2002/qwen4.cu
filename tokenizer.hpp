#pragma once

#include "gguf.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct Tokenizer {
    std::vector<std::string> id_to_token;
    std::vector<std::string> id_to_bytes;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::vector<std::pair<std::string, int32_t>> special_tokens;

    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    int32_t eos_id = 248046;
    int32_t pad_id = 248044;

    void init(const VocabData& vocab);
    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
};
