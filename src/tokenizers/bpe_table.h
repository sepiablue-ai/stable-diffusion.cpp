#ifndef __SD_TOKENIZERS_BPE_TABLE_H__
#define __SD_TOKENIZERS_BPE_TABLE_H__

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// The vocabulary of a merges file (one "first second" per line) in a few flat arrays, instead of a tree node and two
// strings for every token: ready in milliseconds, a tenth of the memory, and nothing to take apart afterwards.
class BPETable {
    std::u32string text_;           // the tokens, one after the other
    std::vector<uint32_t> begin_;   // token i is text_[begin_[i], begin_[i + 1])
    std::vector<uint16_t> split_;   // the length of the first half of a merge
    std::vector<int32_t> ids_;      // hash table by text: the token
    std::vector<int32_t> ranks_;    // hash table by the two halves: the merge
    int first_merge_ = 0;
    uint32_t mask_   = 0;

    static uint32_t hash(std::u32string_view s, uint32_t h = 2166136261u) {
        for (char32_t c : s) h = (h ^ static_cast<uint32_t>(c)) * 16777619u;
        return h ^ (h >> 15);
    }

    std::u32string_view text(int i) const {
        return std::u32string_view(text_).substr(begin_[i], begin_[i + 1] - begin_[i]);
    }

    uint32_t pair_hash(std::u32string_view a, std::u32string_view b) const {
        return hash(b, hash(a) * 31u + 7u);
    }

    void add(int id) {  // of two tokens with the same text the later one counts, as when assigning to a map
        const auto s = text(id);
        uint32_t i   = hash(s) & mask_;
        while (ids_[i] >= 0 && text(ids_[i]) != s) i = (i + 1) & mask_;
        ids_[i] = id;
    }

    void push(char32_t c) { text_.push_back(c); }
    void end_token() { begin_.push_back(static_cast<uint32_t>(text_.size())); }

public:
    void build(const std::vector<std::u32string>& first_tokens, const std::string& merges_utf8, const std::vector<std::u32string>& last_tokens) {
        text_.reserve(merges_utf8.size());
        begin_ = {0};
        for (const auto& t : first_tokens) {
            text_ += t;
            end_token();
        }
        first_merge_ = static_cast<int>(first_tokens.size());

        const auto* p    = reinterpret_cast<const unsigned char*>(merges_utf8.data());
        const auto* stop = p + merges_utf8.size();
        size_t line      = text_.size();
        int split        = -1;
        while (p < stop) {
            const unsigned char b = *p;
            if (b == '\n') {
                split_.push_back(static_cast<uint16_t>(split < 0 ? text_.size() - line : static_cast<size_t>(split)));
                end_token();
                line  = text_.size();
                split = -1;
                p++;
            } else if (b == ' ' && split < 0) {
                split = static_cast<int>(text_.size() - line);
                p++;
            } else {
                const int n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
                char32_t c  = n == 1 ? b : b & (0xFF >> (n + 1));
                for (int i = 1; i < n && p + i < stop; i++) c = (c << 6) | (p[i] & 0x3F);
                push(c);
                p += n;
            }
        }
        text_.resize(line);  // a last line without its end does not count
        for (const auto& t : last_tokens) {
            text_ += t;
            end_token();
        }

        uint32_t size = 1024;
        while (size < begin_.size() * 2) size *= 2;
        mask_ = size - 1;
        ids_.assign(size, -1);
        ranks_.assign(size, -1);
        for (int i = 0; i < size_t_to_int(begin_.size() - 1); i++) add(i);
        for (int r = 0; r < size_t_to_int(split_.size()); r++) {
            const auto s = text(first_merge_ + r), a = s.substr(0, split_[r]), b = s.substr(split_[r]);
            uint32_t i = pair_hash(a, b) & mask_;
            while (ranks_[i] >= 0 && !(split_[ranks_[i]] == split_[r] && text(first_merge_ + ranks_[i]) == s)) i = (i + 1) & mask_;
            ranks_[i] = r;
        }
    }

    bool empty() const { return begin_.empty(); }
    int tokens() const { return empty() ? 0 : static_cast<int>(begin_.size()) - 1; }
    int merges() const { return static_cast<int>(split_.size()); }

    // -1 when there is none
    int id(std::u32string_view s) const {
        uint32_t i = hash(s) & mask_;
        while (ids_[i] >= 0 && text(ids_[i]) != s) i = (i + 1) & mask_;
        return ids_[i];
    }
    int rank(std::u32string_view a, std::u32string_view b) const {
        uint32_t i = pair_hash(a, b) & mask_;
        while (ranks_[i] >= 0) {
            const auto s = text(first_merge_ + ranks_[i]);
            if (split_[ranks_[i]] == a.size() && s.size() == a.size() + b.size() && s.substr(0, a.size()) == a && s.substr(a.size()) == b) break;
            i = (i + 1) & mask_;
        }
        return ranks_[i];
    }
    std::u32string token(int i) const { return std::u32string(text(i)); }

private:
    static int size_t_to_int(size_t n) { return static_cast<int>(n); }
};

#endif  // __SD_TOKENIZERS_BPE_TABLE_H__
