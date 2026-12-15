#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <limits>

using namespace std;

namespace {

string cp_to_utf8(uint32_t cp) {
    string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

bool is_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
bool is_digit(unsigned char c)  { return c >= '0' && c <= '9'; }
bool is_space(unsigned char c)  { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; }

vector<string> pretokenize(const string& s) {
    vector<string> pieces;
    size_t i = 0, n = s.size();

    auto contraction_len = [&](size_t p) -> size_t {
        if (p + 1 >= n || s[p] != '\'') return 0;
        char c1 = tolower(static_cast<unsigned char>(s[p + 1]));
        if (p + 2 < n) {
            char c2 = tolower(static_cast<unsigned char>(s[p + 2]));
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') ? 2 : 0;
    };

    while (i < n) {
        if (size_t clen = contraction_len(i)) {
            pieces.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }

        unsigned char c = s[i];
        if (is_digit(c)) {
            pieces.push_back(s.substr(i, 1));
            i++;
            continue;
        }

        if (is_letter(c) || c >= 0x80 ||
            (c != '\r' && c != '\n' && !is_digit(c) && i + 1 < n &&
             (is_letter(s[i + 1]) || static_cast<unsigned char>(s[i + 1]) >= 0x80))) {
            size_t start = i;
            if (!is_letter(c) && c < 0x80) i++;
            while (i < n && (is_letter(s[i]) || static_cast<unsigned char>(s[i]) >= 0x80)) i++;
            pieces.push_back(s.substr(start, i - start));
            continue;
        }

        if (c == '\r' || c == '\n') {
            size_t start = i;
            while (i < n && (s[i] == '\r' || s[i] == '\n')) i++;
            pieces.push_back(s.substr(start, i - start));
            continue;
        }

        if (is_space(c)) {
            size_t start = i;
            while (i < n && is_space(s[i]) && s[i] != '\r' && s[i] != '\n') i++;
            if (i < n && (s[i] == '\r' || s[i] == '\n')) {
                while (i < n && (s[i] == '\r' || s[i] == '\n')) i++;
            } else if (i - start > 1 && i < n && !is_space(s[i])) {
                i--;
            }
            pieces.push_back(s.substr(start, i - start));
            continue;
        }

        size_t start = i;
        while (i < n) {
            unsigned char u = s[i];
            if (is_space(u) || is_letter(u) || is_digit(u) || u >= 0x80) break;
            i++;
        }
        while (i < n && (s[i] == '\r' || s[i] == '\n')) i++;
        pieces.push_back(s.substr(start, i - start));
    }
    return pieces;
}

} // namespace

void Tokenizer::init(const VocabData& vocab) {
    eos_id = vocab.eos_id;
    pad_id = vocab.pad_id;
    id_to_token = vocab.tokens;

    // Build GPT-2 byte <-> printable unicode table (so spaces become 'Ġ', newlines become 'Ċ')
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_utf8[b] = cp_to_utf8(cp);
        utf8_to_byte[byte_to_utf8[b]] = static_cast<uint8_t>(b);
    }

    token_to_id.reserve(id_to_token.size() * 2);
    id_to_bytes.resize(id_to_token.size());
    for (size_t i = 0; i < id_to_token.size(); ++i) {
        const auto& tok = id_to_token[i];
        token_to_id[tok] = static_cast<int32_t>(i);
        bool is_special = (i < vocab.token_types.size() && vocab.token_types[i] == 3);
        if (is_special && !tok.empty()) {
            special_tokens.emplace_back(tok, static_cast<int32_t>(i));
            id_to_bytes[i] = tok;
        } else {
            string raw;
            size_t p = 0;
            while (p < tok.size()) {
                unsigned char c = tok[p];
                size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
                if (p + len > tok.size()) break;
                auto it = utf8_to_byte.find(tok.substr(p, len));
                if (it != utf8_to_byte.end()) raw.push_back(static_cast<char>(it->second));
                else raw.append(tok, p, len);
                p += len;
            }
            id_to_bytes[i] = move(raw);
        }
    }

    sort(special_tokens.begin(), special_tokens.end(),
         [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks.reserve(vocab.merges.size() * 2);
    for (size_t i = 0; i < vocab.merges.size(); ++i)
        merge_ranks[vocab.merges[i]] = static_cast<int32_t>(i);
}

vector<int32_t> Tokenizer::encode(const string& text) const {
    vector<int32_t> ids;

    auto bpe_piece = [&](const string& piece) {
        vector<string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) syms.push_back(byte_to_utf8[b]);

        while (syms.size() > 1) {
            int32_t best_rank = numeric_limits<int32_t>::max();
            size_t best_idx = string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_ranks.find(syms[i] + " " + syms[i + 1]);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == string::npos) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }

        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) ids.push_back(it->second);
        }
    };

    size_t pos = 0;
    while (pos < text.size()) {
        int32_t found_sp = -1;
        size_t found_len = 0;
        for (const auto& [sp, id] : special_tokens) {
            if (pos + sp.size() <= text.size() && text.compare(pos, sp.size(), sp) == 0) {
                found_sp = id;
                found_len = sp.size();
                break;
            }
        }
        if (found_sp >= 0) {
            ids.push_back(found_sp);
            pos += found_len;
            continue;
        }

        size_t next_sp = text.size();
        for (const auto& [sp, id] : special_tokens) {
            size_t p = text.find(sp, pos);
            if (p != string::npos && p < next_sp) next_sp = p;
        }

        for (const auto& piece : pretokenize(text.substr(pos, next_sp - pos)))
            bpe_piece(piece);
        pos = next_sp;
    }
    return ids;
}

string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes.size()) return "";
    return id_to_bytes[id];
}

string Tokenizer::decode(const vector<int32_t>& ids) const {
    string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}
