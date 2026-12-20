#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "model.hpp"

using namespace std;

bool Model::load(const GgufFile& gguf) {
    slab_bytes = 0;
    const string exps_suffix = "_exps.weight";

    for(const auto& t : gguf.tensors) {
        const string& name = t.name;
        if(name == "per_layer_token_embd.weight") {
            continue;
        }
        if(name.rfind("blk.40.", 0) == 0) {
            continue;
        }
        if(name.find(".indexer.") != string::npos) {
            continue;
        }
        if(name.size() >= exps_suffix.size() && name.compare(name.size() - exps_suffix.size(), exps_suffix.size(), exps_suffix) == 0) {
            continue;
        }
        slab_bytes += (t.nbytes + 255) & ~255ULL;
    }

    if(cudaMalloc(&vram_slab, slab_bytes) != cudaSuccess) {
        return false;
    }
    FILE* fp = fopen(gguf.path.c_str(), "rb");
    if(!fp) {
        destroy();
        return false;
    }
    vector<uint8_t> buf(16 * 1024 * 1024);
    size_t cursor = 0;

    bool ok = true;
    auto upload = [&](const std::string& name) -> void* {
        const TensorInfo& t = gguf.require(name);
        if(cursor + t.nbytes > slab_bytes) {
            ok = false;
            return nullptr;
        }
        fseeko(fp, (off_t)t.file_offset, SEEK_SET);
        size_t done = 0;
        size_t chunk = min<size_t>(buf.size(), t.nbytes - done);
        while(done<t.nbytes) {
            chunk = min<size_t>(buf.size(), t.nbytes - done);
            if(fread(buf.data(), 1, chunk, fp) != chunk) {
                ok = false;
                return nullptr;
            }        
            if(cudaMemcpy(vram_slab + cursor + done, buf.data(), chunk, cudaMemcpyHostToDevice) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            done += chunk;
        }
        void* ptr = vram_slab + cursor;
        cursor += (t.nbytes + 255) & ~255ULL;
        return ptr;
    };

    token_embd = upload("token_embd.weight");
    output = upload("output.weight");
    output_hc_norm = (float*)upload("output_hc_norm.weight");
    output_hc_down = upload("output_hc_down.weight");
    output_hc_up = upload("output_hc_up.weight");

    const TensorInfo& ple_tbl = gguf.require("per_layer_token_embd.weight");
    ple_table_off = ple_tbl.file_offset;
    ple_row_bytes = ple_tbl.nbytes / ple_tbl.dims[1];

    ple.key = upload("blk.1.ple_key.weight");
    ple.value = upload("blk.1.ple_value.weight");
    ple.norm_key = (float*)upload("blk.1.ple_norm_key.weight");
    ple.norm_query = (float*)upload("blk.1.ple_norm_query.weight");
    ple.norm_conv = (float*)upload("blk.1.ple_norm_conv.weight");
    ple.conv1d = upload("blk.1.ple_conv1d.weight");

    for(int l=0; l<N_LAYERS; l++) {
        LayerWeights& L = layers[l];
        string p = "blk." + to_string(l) + ".";
        L.hc_attn_norm = (float*)upload(p + "hc_attn_norm.weight");
        L.hc_attn_down_inject = upload(p + "hc_attn_down_inject.weight");
        L.hc_attn_up = upload(p + "hc_attn_up.weight");
        L.hc_ffn_norm = (float*)upload(p + "hc_ffn_norm.weight");
        L.hc_ffn_down_inject = upload(p + "hc_ffn_down_inject.weight");
        L.hc_ffn_up = upload(p + "hc_ffn_up.weight");

        L.is_attn = (l % 4 == 3);
        if(L.is_attn) {
            L.attn_q = upload(p + "attn_q.weight");
            L.attn_k = upload(p + "attn_k.weight");
            L.attn_v = upload(p + "attn_v.weight");
            L.attn_q_norm = (float*)upload(p + "attn_q_norm.weight");
            L.attn_k_norm = (float*)upload(p + "attn_k_norm.weight");
            L.attn_output = upload(p + "attn_output.weight");
        }
        else {
            L.attn_qkv_gate = upload(p + "attn_qkv_gate.weight");
            L.ssm_conv1d = (float*)upload(p + "ssm_conv1d.weight");
            L.ssm_beta_alpha = (float*)upload(p + "ssm_beta_alpha.weight");
            L.ssm_a = (float*)upload(p + "ssm_a");
            L.ssm_dt_bias = (float*)upload(p + "ssm_dt.bias");
            L.ssm_norm = (float*)upload(p + "ssm_norm.weight");
            L.ssm_out = upload(p + "ssm_out.weight");
        }
        L.ffn_gate_inp = (float*)upload(p + "ffn_gate_inp.weight");
        L.ffn_gate_inp_shexp = (float*)upload(p + "ffn_gate_inp_shexp.weight");
        L.ffn_gate_shexp = upload(p + "ffn_gate_shexp.weight");
        L.ffn_up_shexp = upload(p + "ffn_up_shexp.weight");
        L.ffn_down_shexp = upload(p + "ffn_down_shexp.weight");

        const TensorInfo& g = gguf.require(p + "ffn_gate_exps.weight");
        const TensorInfo& u = gguf.require(p + "ffn_up_exps.weight");
        const TensorInfo& d = gguf.require(p + "ffn_down_exps.weight");
        L.exp_meta = {
            g.file_offset, u.file_offset, d.file_offset,
            (size_t)(g.nbytes / 256), (size_t)(u.nbytes / 256), (size_t)(d.nbytes / 256)
        };
        L.exp_gate_type = g.type;
        L.exp_up_type = u.type;
        L.exp_down_type = d.type;
    }

    fclose(fp);
    if(!ok) {
        destroy();
        return false;
    }
    return true;
}

void Model::destroy() {
    if(vram_slab) { 
        cudaFree(vram_slab); 
        vram_slab = nullptr; 
    }
}
