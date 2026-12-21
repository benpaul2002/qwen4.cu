#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "engine.hpp"
#include "tokenizer.hpp"

using namespace std;

static int32_t sample_token(const vector<float>& logits, float temp, int top_k, mt19937& rng) {
    if(temp<=0.0f) {
        return (int32_t)(max_element(logits.begin(), logits.end()) - logits.begin());
    }

    int n = (int)logits.size();
    int k = min(top_k, n);
    vector<pair<float, int32_t>> cand(n);
    for(int i=0; i<n; i++) {
        cand[i] = {logits[i], i};
    }
    partial_sort(cand.begin(), cand.begin() + k, cand.end(), greater<pair<float, int32_t>>());

    float max_v = cand[0].first;
    vector<float> probs(k);
    float sum = 0.0f;
    for(int i=0; i<k; i++) {
        probs[i] = expf((cand[i].first - max_v) / temp);
        sum += probs[i];
    }

    uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng);
    float acc = 0.0f;
    for(int i=0; i<k; i++) {
        acc += probs[i];
        if(r<=acc) {
            return cand[i].second;
        }
    }
    return cand[k - 1].second;
}

static void run_turn(Engine& eng, const Tokenizer& tok, const string& user_msg, vector<float>& logits, mt19937& rng, int max_new) {
    eng.reset();
    string prompt = "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    vector<int32_t> tokens = tok.encode(prompt);

    uint64_t hits_before = eng.cache.hits;
    uint64_t misses_before = eng.cache.misses;

    auto tp0 = chrono::steady_clock::now();
    for(int pos=0; pos<(int)tokens.size(); pos++) {
        if(!eng.forward(tokens.data(), pos)) {
            cerr<<"Forward failed during prefill"<<endl;
            return;
        }
    }
    auto tp1 = chrono::steady_clock::now();

    cout<<"Qwen4: "<<flush;
    auto td0 = chrono::steady_clock::now();
    int gen = 0;
    for(int step=0; step<max_new; step++) {
        cudaMemcpy(logits.data(), eng.state.logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost);
        int32_t next_tok = sample_token(logits, 0.7f, 20, rng);
        if(next_tok == tok.eos_id || next_tok == tok.pad_id) {
            break;
        }
        cout<<tok.decode_token(next_tok)<<flush;
        tokens.push_back(next_tok);
        gen++;
        if((int)tokens.size() >= eng.state.max_seq) {
            break;
        }
        if(!eng.forward(tokens.data(), (int)tokens.size() - 1)) {
            cerr<<"\nForward failed during decode"<<endl;
            break;
        }
    }
    auto td1 = chrono::steady_clock::now();

    double prefill_s = chrono::duration<double>(tp1 - tp0).count();
    double decode_s = chrono::duration<double>(td1 - td0).count();
    uint64_t dhits = eng.cache.hits - hits_before;
    uint64_t dmisses = eng.cache.misses - misses_before;
    double hit_pct = 100.0 * dhits / max<uint64_t>(1, dhits + dmisses);

    cout<<"\n["<<tokens.size() - gen<<" prefill in "<<prefill_s<<"s | "
        <<gen<<" tok in "<<decode_s<<"s ("<<(gen / max(decode_s, 1e-6))<<" tok/s) | "
        <<"cache "<<hit_pct<<"%]\n";
}

int main(int argc, char** argv) {
    auto t0 = chrono::steady_clock::now();
    Engine eng;
    if(!eng.init("Qwen4-35B-A3B-IQ4_NL.gguf", 2048, 1300)) {
        cerr<<"Failed to initialize engine"<<endl;
        return 1;
    }
    Tokenizer tok;
    tok.init(eng.gguf.vocab);
    auto t1 = chrono::steady_clock::now();
    cout<<"Ready in "<<chrono::duration<double>(t1 - t0).count()<<"s\n";

    vector<float> logits(RunState::VOCAB_SIZE);
    mt19937 rng(random_device{}());

    if(argc > 1) {
        run_turn(eng, tok, argv[1], logits, rng, 512);
        eng.destroy();
        return 0;
    }

    string line;
    while(true) {
        cout<<"\nYou: "<<flush;
        if(!getline(cin, line)) {
            break;
        }
        if(line == "quit" || line == "exit") {
            break;
        }
        if(line.empty()) {
            continue;
        }
        run_turn(eng, tok, line, logits, rng, 512);
    }

    eng.destroy();
    return 0;
}
