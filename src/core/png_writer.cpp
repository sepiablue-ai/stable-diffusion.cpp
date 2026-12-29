#include "core/png_writer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {
    // ---- checksums
    struct CRC {
        uint32_t t[8][256];
        CRC() {
            for (uint32_t i = 0; i < 256; i++) {
                uint32_t c = i;
                for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                t[0][i] = c;
            }
            for (int s = 1; s < 8; s++)
                for (int i = 0; i < 256; i++) t[s][i] = t[0][t[s - 1][i] & 255] ^ (t[s - 1][i] >> 8);
        }
        uint32_t of(const uint8_t* p, size_t n) const {
            uint32_t c = ~0u;
            for (; n >= 8; n -= 8, p += 8) {
                const uint32_t a = c ^ (p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24);
                c = t[7][a & 255] ^ t[6][a >> 8 & 255] ^ t[5][a >> 16 & 255] ^ t[4][a >> 24] ^ t[3][p[4]] ^ t[2][p[5]] ^ t[1][p[6]] ^ t[0][p[7]];
            }
            for (; n; n--, p++) c = t[0][(c ^ *p) & 255] ^ (c >> 8);
            return ~c;
        }
    };

    struct Adler {
        uint32_t a = 1, b = 0;
        size_t n = 0;
        void of(const uint8_t* p, size_t count) {
            n = count;
            while (count) {
                const size_t k = std::min<size_t>(count, 5552);
                for (size_t i = 0; i < k; i++) {
                    a += p[i];
                    b += a;
                }
                a %= 65521;
                b %= 65521;
                p += k;
                count -= k;
            }
        }
        void join(const Adler& next) {  // this, then next
            const uint64_t len = next.n % 65521;
            b                  = static_cast<uint32_t>((b + next.b + len * (a + 65521 - 1)) % 65521);
            a                  = (a + next.a + 65521 - 1) % 65521;
            n += next.n;
        }
    };

    // ---- deflate
    struct Bits {
        std::vector<uint8_t>& out;
        uint64_t buffer = 0;
        int count       = 0;
        void put(uint32_t value, int bits) {
            buffer |= uint64_t(value) << count;
            count += bits;
            while (count >= 8) {
                out.push_back(static_cast<uint8_t>(buffer));
                buffer >>= 8;
                count -= 8;
            }
        }
        void align() {
            if (count) put(0, 8 - count);
        }
    };

    // Code lengths (at most `limit`) and codes, bits in the order deflate writes them
    template <size_t N>
    struct Huffman {
        std::array<uint8_t, N> length{};
        std::array<uint16_t, N> code{};

        void build(const std::array<uint32_t, N>& freq, int limit) {
            std::vector<std::pair<uint32_t, int>> leaves;
            for (size_t i = 0; i < N; i++)
                if (freq[i]) leaves.emplace_back(freq[i], static_cast<int>(i));
            length.fill(0);
            if (leaves.size() == 1) {
                length[leaves[0].second] = 1;
            } else if (!leaves.empty()) {
                std::sort(leaves.begin(), leaves.end());
                // two queues: the leaves, and the inner nodes in the order they are made
                const int n = static_cast<int>(leaves.size());
                std::vector<uint64_t> weight(2 * n);
                std::vector<int> parent(2 * n);
                for (int i = 0; i < n; i++) weight[i] = leaves[i].first;
                int leaf = 0, inner = n;
                for (int next = n; next < 2 * n - 1; next++) {
                    int pick[2];
                    for (int& k : pick) k = leaf < n && (inner >= next || weight[leaf] <= weight[inner]) ? leaf++ : inner++;
                    weight[next]    = weight[pick[0]] + weight[pick[1]];
                    parent[pick[0]] = parent[pick[1]] = next;
                }
                std::vector<int> depth(2 * n);
                std::array<int, 64> per_length{};
                for (int i = 2 * n - 3; i >= 0; i--) {
                    depth[i] = depth[parent[i]] + 1;
                    if (i < n) per_length[std::min(depth[i], limit)]++;
                }
                // too long codes were cut to the limit: make room by lengthening shorter ones
                int64_t total = 0;
                for (int l = 1; l <= limit; l++) total += int64_t(per_length[l]) << (limit - l);
                while (total > int64_t(1) << limit) {
                    int l = limit - 1;
                    while (!per_length[l]) l--;
                    per_length[l]--;
                    per_length[l + 1] += 2;
                    per_length[limit]--;
                    total--;
                }
                int at = 0;  // the rarest symbols take the longest codes
                for (int l = limit; l > 0; l--)
                    for (int k = per_length[l]; k > 0; k--) length[leaves[at++].second] = static_cast<uint8_t>(l);
            }
            std::array<int, 17> next{}, seen{};
            for (auto l : length) seen[l]++;
            seen[0] = 0;
            for (int l = 1; l <= 16; l++) next[l] = (next[l - 1] + seen[l - 1]) << 1;
            for (size_t i = 0; i < N; i++) {
                uint32_t c = length[i] ? next[length[i]]++ : 0, r = 0;
                for (int k = 0; k < length[i]; k++) r |= (c >> k & 1) << (length[i] - 1 - k);
                code[i] = static_cast<uint16_t>(r);
            }
        }
    };

    struct Tables {
        uint8_t length_symbol[259];                 // of a match of this length, minus 257
        uint16_t length_base[29];
        uint8_t length_extra[29];
        uint16_t distance_base[30];
        uint8_t distance_extra[30];
        Tables() {
            int base = 3;
            for (int i = 0; i < 28; i++) {
                length_extra[i] = static_cast<uint8_t>(i < 8 ? 0 : i / 4 - 1);
                length_base[i]  = static_cast<uint16_t>(base);
                for (int k = 0; k < 1 << length_extra[i] && base < 259; k++) length_symbol[base++] = static_cast<uint8_t>(i);
            }
            length_base[28]    = 258;
            length_extra[28]   = 0;
            length_symbol[258] = 28;
            base = 1;
            for (int i = 0; i < 30; i++) {
                distance_extra[i] = static_cast<uint8_t>(i < 4 ? 0 : i / 2 - 1);
                distance_base[i]  = static_cast<uint16_t>(base);
                base += 1 << distance_extra[i];
            }
        }
        int distance_symbol(uint32_t d) const {
            if (d <= 4) return static_cast<int>(d) - 1;
            const uint32_t v = d - 1;
            int log = 31;
            while (!(v >> log)) log--;
            return 2 * log + static_cast<int>(v >> (log - 1) & 1);
        }
    };

    const Tables& tables() {
        static const Tables t;
        return t;
    }

    void write_block(Bits& out, const std::vector<uint32_t>& symbols, bool last) {  // a literal, or length << 16 | distance
        const auto& t = tables();
        std::array<uint32_t, 286> lit{};
        std::array<uint32_t, 30> dist{};
        for (uint32_t s : symbols) {
            if (s < 256) {
                lit[s]++;
            } else {
                lit[257 + t.length_symbol[s >> 16]]++;
                dist[t.distance_symbol(s & 0xFFFF)]++;
            }
        }
        lit[256] = 1;
        if (std::all_of(dist.begin(), dist.end(), [](uint32_t f) { return f == 0; })) dist[0] = 1;
        Huffman<286> lh;
        Huffman<30> dh;
        lh.build(lit, 15);
        dh.build(dist, 15);
        int n_lit = 286, n_dist = 30;
        while (n_lit > 257 && !lh.length[n_lit - 1]) n_lit--;
        while (n_dist > 1 && !dh.length[n_dist - 1]) n_dist--;

        // the code lengths, with repeats, in a Huffman code of their own
        std::vector<uint8_t> all(lh.length.begin(), lh.length.begin() + n_lit);
        all.insert(all.end(), dh.length.begin(), dh.length.begin() + n_dist);
        std::vector<std::pair<uint8_t, uint8_t>> runs;  // symbol, value of its extra bits
        for (size_t i = 0; i < all.size();) {
            size_t n = 1;
            while (i + n < all.size() && all[i + n] == all[i]) n++;
            i += n;
            const uint8_t v = all[i - 1];
            if (v == 0) {
                for (; n >= 11; n -= std::min<size_t>(n, 138)) runs.emplace_back(uint8_t(18), static_cast<uint8_t>(std::min<size_t>(n, 138) - 11));
                if (n >= 3) {
                    runs.emplace_back(uint8_t(17), static_cast<uint8_t>(n - 3));
                    n = 0;
                }
            } else {
                runs.emplace_back(v, uint8_t(0));
                n--;
                for (; n >= 3; n -= std::min<size_t>(n, 6)) runs.emplace_back(uint8_t(16), static_cast<uint8_t>(std::min<size_t>(n, 6) - 3));
            }
            for (; n; n--) runs.emplace_back(v, uint8_t(0));
        }
        std::array<uint32_t, 19> freq{};
        for (const auto& r : runs) freq[r.first]++;
        Huffman<19> ch;
        ch.build(freq, 7);
        static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        int n_code                     = 19;
        while (n_code > 4 && !ch.length[order[n_code - 1]]) n_code--;

        out.put(last ? 1 : 0, 1);
        out.put(2, 2);
        out.put(n_lit - 257, 5);
        out.put(n_dist - 1, 5);
        out.put(n_code - 4, 4);
        for (int i = 0; i < n_code; i++) out.put(ch.length[order[i]], 3);
        for (const auto& r : runs) {
            out.put(ch.code[r.first], ch.length[r.first]);
            if (r.first >= 16) out.put(r.second, r.first == 16 ? 2 : r.first == 17 ? 3 : 7);
        }
        for (uint32_t s : symbols) {
            if (s < 256) {
                out.put(lh.code[s], lh.length[s]);
            } else {
                const uint32_t len = s >> 16, d = s & 0xFFFF;
                const int ls = t.length_symbol[len], ds = t.distance_symbol(d);
                out.put(lh.code[257 + ls], lh.length[257 + ls]);
                out.put(len - t.length_base[ls], t.length_extra[ls]);
                out.put(dh.code[ds], dh.length[ds]);
                out.put(d - t.distance_base[ds], t.distance_extra[ds]);
            }
        }
        out.put(lh.code[256], lh.length[256]);
    }

    void deflate(const uint8_t* p, size_t n, bool last, std::vector<uint8_t>& bytes) {
        Bits out{bytes};
        std::vector<int32_t> head(1 << 15, -1);
        std::vector<uint32_t> symbols;
        symbols.reserve(1 << 16);
        const auto load = [&](size_t i) {
            uint32_t v;
            std::memcpy(&v, p + i, 4);
            return v;
        };
        for (size_t i = 0; i < n;) {
            size_t length = 0, distance = 0;
            if (i + 4 <= n) {
                const uint32_t v = load(i);
                int32_t& h       = head[(v * 2654435761u) >> 17];
                if (h >= 0 && i - h <= 32768 && load(h) == v) {
                    const size_t most = std::min<size_t>(258, n - i);
                    distance          = i - h;
                    length            = 4;
                    while (length < most && p[h + length] == p[i + length]) length++;
                }
                h = static_cast<int32_t>(i);
            }
            // a distance of 32768 does not fit beside the length in 32 bits
            if (length >= 4 && distance < 32768) {
                symbols.push_back(static_cast<uint32_t>(length << 16 | distance));
                i += length;
            } else {
                symbols.push_back(p[i++]);
            }
            if (symbols.size() == 1 << 16) {
                write_block(out, symbols, false);
                symbols.clear();
            }
        }
        write_block(out, symbols, last);
        if (!last) {  // an empty stored block: the next strip starts at a whole byte
            out.put(0, 3);
            out.align();
            for (uint8_t b : {0, 0, 0xFF, 0xFF}) bytes.push_back(b);
        }
        out.align();
    }

    // ---- filters
    inline uint8_t paeth(int a, int b, int c) {
        const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        return static_cast<uint8_t>(pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
    }

    // `up` is the row above, or zeros; x[-1] stands for the pixel to the left: rows are given with `channels` zeros before them
    void filter(int type, const uint8_t* x, const uint8_t* up, int n, int channels, uint8_t* o) {
        const uint8_t *a = x - channels, *c = up - channels;
        switch (type) {
            case 0: std::memcpy(o, x, n); break;
            case 1: for (int i = 0; i < n; i++) o[i] = static_cast<uint8_t>(x[i] - a[i]); break;
            case 2: for (int i = 0; i < n; i++) o[i] = static_cast<uint8_t>(x[i] - up[i]); break;
            case 3: for (int i = 0; i < n; i++) o[i] = static_cast<uint8_t>(x[i] - ((a[i] + up[i]) >> 1)); break;
            default: for (int i = 0; i < n; i++) o[i] = static_cast<uint8_t>(x[i] - paeth(a[i], up[i], c[i])); break;
        }
    }

    uint32_t cost(const uint8_t* o, int n) {
        uint32_t s = 0;
        for (int i = 0; i < n; i++) s += static_cast<uint32_t>(std::abs(static_cast<int8_t>(o[i])));
        return s;
    }

    void put32(std::vector<uint8_t>& v, uint32_t x) {
        for (int s = 24; s >= 0; s -= 8) v.push_back(static_cast<uint8_t>(x >> s));
    }
}  // namespace

std::vector<uint8_t> sd_encode_png(const uint8_t* pixels, int width, int height, int channels, int threads) {
    static const CRC crc;
    tables();
    const int n = width * channels;
    if (threads <= 0) threads = static_cast<int>(std::min(16u, std::max(1u, std::thread::hardware_concurrency() / 2)));
    // strips of at least 64 KB: a smaller one would lose too much by starting anew
    const int strips = std::max(1, std::min({height, 2 * threads, static_cast<int>(size_t(n) * height / 65536)}));
    threads          = std::min(threads, strips);

    struct Strip {
        std::vector<uint8_t> data;  // of the IDAT chunk
        uint32_t crc = 0;
        Adler adler;
    };
    std::vector<Strip> done(strips);
    std::atomic<int> next{0};
    const auto work = [&] {
        std::vector<uint8_t> raw, best(n), row(n), above(n + channels), current(n + channels);
        for (int s; (s = next.fetch_add(1)) < strips;) {
            const int y0 = static_cast<int>(int64_t(height) * s / strips), y1 = static_cast<int>(int64_t(height) * (s + 1) / strips);
            raw.clear();
            raw.reserve(size_t(n + 1) * (y1 - y0));
            std::fill(above.begin(), above.end(), uint8_t(0));
            if (y0) std::memcpy(above.data() + channels, pixels + size_t(y0 - 1) * n, n);
            for (int y = y0; y < y1; y++) {
                std::memcpy(current.data() + channels, pixels + size_t(y) * n, n);
                int type        = 0;
                uint32_t lowest = ~0u;
                for (int f = 0; f < 5; f++) {
                    filter(f, current.data() + channels, above.data() + channels, n, channels, row.data());
                    const uint32_t c = cost(row.data(), n);
                    if (c < lowest) {
                        lowest = c;
                        type   = f;
                        best.swap(row);
                    }
                }
                raw.push_back(static_cast<uint8_t>(type));
                raw.insert(raw.end(), best.begin(), best.end());
                above.swap(current);
            }
            auto& d = done[s];
            d.adler.of(raw.data(), raw.size());
            d.data = {'I', 'D', 'A', 'T'};
            d.data.reserve(raw.size());
            if (s == 0) d.data.insert(d.data.end(), {0x78, 0x5E});
            deflate(raw.data(), raw.size(), s + 1 == strips, d.data);
            if (s + 1 < strips) d.crc = crc.of(d.data.data(), d.data.size());
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; i++) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();

    Adler sum = done[0].adler;
    for (int s = 1; s < strips; s++) sum.join(done[s].adler);
    put32(done.back().data, sum.b << 16 | sum.a);
    done.back().crc = crc.of(done.back().data.data(), done.back().data.size());

    std::vector<uint8_t> out = {137, 80, 78, 71, 13, 10, 26, 10};
    size_t total             = 64;
    for (const auto& d : done) total += d.data.size() + 8;
    out.reserve(total);
    const auto chunk = [&](const std::vector<uint8_t>& data, uint32_t c) {
        put32(out, static_cast<uint32_t>(data.size() - 4));
        out.insert(out.end(), data.begin(), data.end());
        put32(out, c);
    };
    static const uint8_t color[5] = {0, 0, 4, 2, 6};
    std::vector<uint8_t> head     = {'I', 'H', 'D', 'R'};
    put32(head, static_cast<uint32_t>(width));
    put32(head, static_cast<uint32_t>(height));
    head.insert(head.end(), {8, color[channels], 0, 0, 0});
    chunk(head, crc.of(head.data(), head.size()));
    for (const auto& d : done) chunk(d.data, d.crc);
    const std::vector<uint8_t> end = {'I', 'E', 'N', 'D'};
    chunk(end, crc.of(end.data(), end.size()));
    return out;
}
