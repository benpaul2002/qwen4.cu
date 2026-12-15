#include "gguf.hpp"
#include "tokenizer.hpp"
#include <iostream>

using namespace std;

int main() {
    GgufFile g;
    if (!g.load("Qwen4-35B-A3B-IQ4_NL.gguf", true)) return 1;

    cout << "Loaded GGUF v" << g.version << " | " << g.tensors.size() << " tensors\n";

    Tokenizer tok;
    tok.init(g.vocab);

    string prompt = "<|im_start|>user\nHello 2026!<|im_end|>\n";
    auto ids = tok.encode(prompt);

    cout << "Encoded " << ids.size() << " tokens:\n";
    for (int32_t id : ids) {
        cout << "  " << id << " -> [" << tok.decode_token(id) << "]\n";
    }
    cout << "Roundtrip match: " << (tok.decode(ids) == prompt ? "OK" : "MISMATCH") << endl;
    return 0;
}
