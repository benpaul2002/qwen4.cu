#include "gguf.hpp"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>

using namespace std;

const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:    return "F32";
        case GgmlType::F16:    return "F16";
        case GgmlType::BF16:   return "BF16";
        case GgmlType::Q4_0:   return "Q4_0";
        case GgmlType::Q8_0:   return "Q8_0";
        case GgmlType::Q6_K:   return "Q6_K";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::I32:    return "I32";
        default:               return "OTHER";
    }
}

size_t ggml_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32: case GgmlType::F16: case GgmlType::BF16:
        case GgmlType::I8: case GgmlType::I16: case GgmlType::I32:
        case GgmlType::I64: case GgmlType::F64:
            return 1;
        case GgmlType::Q4_0: case GgmlType::Q4_1: case GgmlType::Q5_0:
        case GgmlType::Q5_1: case GgmlType::Q8_0: case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:
            return 32;
        default:
            return 256;
    }
}

size_t ggml_type_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:     return 2;
        case GgmlType::BF16:    return 2;
        case GgmlType::I8:      return 1;
        case GgmlType::I16:     return 2;
        case GgmlType::I32:     return 4;
        case GgmlType::I64:     return 8;
        case GgmlType::F64:     return 8;
        case GgmlType::Q4_0:    return 18;
        case GgmlType::Q4_1:    return 20;
        case GgmlType::Q5_0:    return 22;
        case GgmlType::Q5_1:    return 24;
        case GgmlType::Q8_0:    return 34;
        case GgmlType::Q8_1:    return 36;
        case GgmlType::Q2_K:    return 84;
        case GgmlType::Q3_K:    return 110;
        case GgmlType::Q4_K:    return 144;
        case GgmlType::Q5_K:    return 176;
        case GgmlType::Q6_K:    return 210;
        case GgmlType::Q8_K:    return 292;
        case GgmlType::IQ4_NL:  return 18;
        case GgmlType::IQ4_XS:  return 136;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ3_S:   return 110;
        case GgmlType::IQ2_XXS: return 66;
        case GgmlType::IQ2_XS:  return 74;
        case GgmlType::IQ2_S:   return 82;
        case GgmlType::IQ1_S:   return 50;
        case GgmlType::IQ1_M:   return 56;
        default:                return 0;
    }
}

namespace {

// Simple 1 MB buffered reader so we read the ~10 MB GGUF header fast
struct Reader {
    FILE* f;
    vector<uint8_t> buf;
    size_t pos = 0, len = 0;
    uint64_t file_pos = 0;

    explicit Reader(FILE* fp) : f(fp), buf(1 << 20) {}

    void refill() {
        size_t rem = len - pos;
        if (rem > 0) memmove(buf.data(), buf.data() + pos, rem);
        pos = 0;
        len = rem + fread(buf.data() + rem, 1, buf.size() - rem, f);
    }

    void read_bytes(void* dst, size_t n) {
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos == len) {
                refill();
                if (len == 0) throw runtime_error("unexpected EOF in GGUF");
            }
            size_t take = min(n, len - pos);
            memcpy(out, buf.data() + pos, take);
            pos += take;
            file_pos += take;
            out += take;
            n -= take;
        }
    }

    void skip(size_t n) {
        while (n > 0) {
            if (pos == len) {
                refill();
                if (len == 0) throw runtime_error("unexpected EOF skipping GGUF");
            }
            size_t take = min(n, len - pos);
            pos += take;
            file_pos += take;
            n -= take;
        }
    }

    template <typename T>
    T read() { T v; read_bytes(&v, sizeof(T)); return v; }

    string read_string() {
        uint64_t n = read<uint64_t>();
        string s(n, '\0');
        if (n > 0) read_bytes(s.data(), n);
        return s;
    }

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3:         return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }

    void skip_value(uint32_t t) {
        if (size_t sz = scalar_size(t)) { skip(sz); return; }
        if (t == 8) { skip(read<uint64_t>()); return; }
        if (t == 9) {
            uint32_t et = read<uint32_t>();
            uint64_t cnt = read<uint64_t>();
            if (size_t esz = scalar_size(et)) skip(esz * cnt);
            else for (uint64_t i = 0; i < cnt; ++i) skip_value(et);
            return;
        }
        throw runtime_error("unknown GGUF value type");
    }

    uint64_t read_uint(uint32_t t) {
        switch (t) {
            case 0:  return read<uint8_t>();
            case 1:  return read<int8_t>();
            case 2:  return read<uint16_t>();
            case 3:  return read<int16_t>();
            case 4:  return read<uint32_t>();
            case 5:  return read<int32_t>();
            case 10: return read<uint64_t>();
            case 11: return read<int64_t>();
            default: throw runtime_error("expected int value");
        }
    }
};

} // namespace

bool GgufFile::load(const string& filepath, bool load_vocab) {
    path = filepath;
    struct stat st{};
    if (stat(filepath.c_str(), &st) != 0) {
        cerr << "Couldn't stat " << filepath << endl;
        return false;
    }
    file_size = st.st_size;

    FILE* fp = fopen(filepath.c_str(), "rb");
    if (!fp) {
        cerr << "Couldn't open " << filepath << endl;
        return false;
    }

    Reader rd(fp);
    char magic[4];
    rd.read_bytes(magic, 4);
    if (memcmp(magic, "GGUF", 4) != 0) {
        fclose(fp);
        cerr << "Bad GGUF magic" << endl;
        return false;
    }

    version = rd.read<uint32_t>();
    uint64_t n_tensors = rd.read<uint64_t>();
    uint64_t n_kv = rd.read<uint64_t>();

    for (uint64_t i = 0; i < n_kv; ++i) {
        string key = rd.read_string();
        uint32_t vtype = rd.read<uint32_t>();

        if (key == "general.alignment") {
            alignment = rd.read_uint(vtype);
        } else if (key == "qwen4exp.ple.eos_token_id") {
            ple.eos_token_id = static_cast<int32_t>(rd.read_uint(vtype));
        } else if (key == "qwen4exp.ple.layer_multipliers" && vtype == 9) {
            uint32_t et = rd.read<uint32_t>();
            uint64_t cnt = rd.read<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = rd.read_uint(et);
                if (j < 3) ple.layer_multipliers[j] = v;
            }
        } else if (key == "qwen4exp.ple.head_offsets" && vtype == 9) {
            uint32_t et = rd.read<uint32_t>();
            uint64_t cnt = rd.read<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = rd.read_uint(et);
                if (j < 16) ple.head_offsets[j] = static_cast<uint32_t>(v);
            }
        } else if (key == "qwen4exp.ple.head_vocab_sizes" && vtype == 9) {
            uint32_t et = rd.read<uint32_t>();
            uint64_t cnt = rd.read<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = rd.read_uint(et);
                if (j < 16) ple.head_vocab_sizes[j] = static_cast<uint32_t>(v);
            }
        } else if (key == "tokenizer.ggml.eos_token_id") {
            vocab.eos_id = static_cast<int32_t>(rd.read_uint(vtype));
        } else if (key == "tokenizer.ggml.padding_token_id") {
            vocab.pad_id = static_cast<int32_t>(rd.read_uint(vtype));
        } else if (load_vocab && key == "tokenizer.ggml.tokens" && vtype == 9) {
            rd.read<uint32_t>();
            uint64_t cnt = rd.read<uint64_t>();
            vocab.tokens.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) vocab.tokens[j] = rd.read_string();
        } else if (load_vocab && key == "tokenizer.ggml.merges" && vtype == 9) {
            rd.read<uint32_t>();
            uint64_t cnt = rd.read<uint64_t>();
            vocab.merges.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) vocab.merges[j] = rd.read_string();
        } else if (load_vocab && key == "tokenizer.ggml.token_type" && vtype == 9) {
            uint32_t et = rd.read<uint32_t>();
            uint64_t cnt = rd.read<uint64_t>();
            vocab.token_types.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) vocab.token_types[j] = static_cast<int32_t>(rd.read_uint(et));
        } else {
            rd.skip_value(vtype);
        }
    }

    tensors.resize(n_tensors);
    tensor_map.reserve(n_tensors * 2);

    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto& ti = tensors[i];
        ti.name = rd.read_string();
        ti.n_dims = rd.read<uint32_t>();
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            uint64_t v = rd.read<uint64_t>();
            if (d < 4) ti.dims[d] = v;
        }
        ti.type = static_cast<GgmlType>(rd.read<uint32_t>());
        ti.offset = rd.read<uint64_t>();
        ti.nbytes = (ti.nelements() / ggml_block_size(ti.type)) * ggml_type_size(ti.type);
        tensor_map[ti.name] = i;
    }

    data_offset = (rd.file_pos + alignment - 1) / alignment * alignment;
    for (auto& ti : tensors) ti.file_offset = data_offset + ti.offset;

    fclose(fp);
    return true;
}

const TensorInfo* GgufFile::find(const string& name) const {
    auto it = tensor_map.find(name);
    return it == tensor_map.end() ? nullptr : &tensors[it->second];
}

const TensorInfo& GgufFile::require(const string& name) const {
    const TensorInfo* t = find(name);
    if (!t) throw runtime_error("missing tensor: " + name);
    return *t;
}
