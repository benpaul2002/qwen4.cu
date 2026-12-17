#include "gguf.hpp"
#include <iostream>
#include <map>

using namespace std;

int main() {
    GgufFile g;
    if (!g.load("Qwen4-35B-A3B-IQ4_NL.gguf", false)) return 1;

    cout << "Loaded GGUF v" << g.version << " | " << g.tensors.size() << " tensors\n\n";

    map<string, int> counts;
    map<string, uint64_t> bytes;
    map<string, const TensorInfo*> example;

    for (const auto& t : g.tensors) {
        string tname = ggml_type_name(t.type);
        if (tname == "OTHER") {
            tname = "TYPE_" + to_string(static_cast<uint32_t>(t.type));
        }
        counts[tname]++;
        bytes[tname] += t.nbytes;
        if (!example.count(tname)) {
            example[tname] = &t;
        }
    }

    for (const auto& [name, cnt] : counts) {
        const TensorInfo* ex = example[name];
        double gb = bytes[name] / (1024.0 * 1024.0 * 1024.0);
        cout << name << ": " << cnt << " tensors, " << gb << " GiB"
             << " (e.g. " << ex->name << " [";
        for (uint32_t d = 0; d < ex->n_dims; d++) {
            if (d > 0) cout << ", ";
            cout << ex->dims[d];
        }
        cout << "])\n";
    }
    return 0;
}
