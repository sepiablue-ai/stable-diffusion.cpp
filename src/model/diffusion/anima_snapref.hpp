#ifndef __SD_MODEL_DIFFUSION_ANIMA_SNAPREF_HPP__
#define __SD_MODEL_DIFFUSION_ANIMA_SNAPREF_HPP__

// SnapRef (https://github.com/ArcAnima/SnapRef) for Anima: a one-image reference adapter.
//
// Ported to C++ / ggml from the SnapRef ComfyUI node (comfyui_nodes/snapref/__init__.py and simple.py,
// commit 17f91ee), Copyright ArcAnima, licensed under the Apache License 2.0 (see LICENSE-SnapRef).
// Changes from the original: rewritten in C++ for stable-diffusion.cpp; Character & Style / Character modes with
// one or more pictures of one character only (no Style, Mix or two-character branches, no ref_guidance); the LoRA
// matrices can be held as Q8_0; the reference K/V are kept in sd.cpp's runner cache as F16.
//
// The reference image is run once through the DiT with the adapter's "ref" LoRA at t = 0 (and the mode
// embedding added to the timestep embedding); the self-attention K/V of every block are kept. While sampling,
// the target tokens attend to [reference K/V ; their own K/V] and the adapter's "tgt" LoRA is on.
// This file reads the adapter (anima_ref_kv/1 safetensors) and holds its LoRA matrices.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <set>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <linux/magic.h>
#include <unistd.h>
#endif

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "json.hpp"

#include "core/util.h"

namespace Anima {

    struct SnapRefLora {
        ggml_tensor* down = nullptr;  // ne = [in, rank]
        ggml_tensor* up   = nullptr;  // ne = [rank, out]
        float scale       = 1.f;      // alpha / rank
    };

    // The LoRA of one stream on one transformer block (missing entries stay empty).
    struct SnapRefBlockLora {
        SnapRefLora self_q, self_k, self_v, self_o, cross_q, cross_o, mlp1, mlp2;
    };

    // How a self-attention layer uses the reference this call.
    struct SnapRefAttention {
        enum class Mode { NONE,
                          RECORD,
                          ATTEND };
        Mode mode = Mode::NONE;
        std::string name;                  // cache prefix; the layer appends ".<block>.k" / ".v"
        std::vector<int64_t> ref_lengths;     // ATTEND: tokens of every cached reference, in order
        std::vector<std::string> ref_names;  // ATTEND: cache prefix of every reference, in order
        std::vector<ggml_tensor*> ref_pe;    // ATTEND: RoPE of every reference (K is kept without it, so that it fits any size)
        const std::map<std::string, ggml_tensor*>* files = nullptr;  // ATTEND: K/V mapped from files, by cache name
        // Experimental RECORD destinations: already allocated in the canonical
        // cache layout, and owned by the reference pass until successful commit.
        const std::map<std::string, ggml_tensor*>* record_files = nullptr;
        std::set<std::string>* record_keys = nullptr;
        ggml_type type     = GGML_TYPE_F16;
        ggml_tensor* mask  = nullptr;  // ATTEND: additive key bias [n_kv, 1] (log strength on the reference keys), or null
    };

    struct SnapRefBlockState {
        const SnapRefBlockLora* lora = nullptr;
        const SnapRefAttention* attn = nullptr;
        int block                    = 0;
        bool last                    = false;
    };

    __STATIC_INLINE__ ggml_tensor* snapref_lora(ggml_context* ctx, const SnapRefLora* lora, ggml_tensor* x, ggml_tensor* out) {
        if (lora == nullptr || lora->down == nullptr) {
            return out;
        }
        auto h = ggml_mul_mat(ctx, lora->down, x);
        h      = ggml_mul_mat(ctx, lora->up, h);
        if (lora->scale != 1.f) {
            h = ggml_scale(ctx, h, lora->scale);
        }
        return ggml_add(ctx, out, h);
    }

    // K/V of one reference in a file (SD_SNAPREF_CACHE), mapped read-only: the reference pass runs once per picture, and
    // the kernel can drop the pages when memory is short. Layout: a 4096-byte header, then k and v of every block.
    class SnapRefFile {
        ggml_context* ctx_            = nullptr;
        ggml_backend_buffer_t buffer_ = nullptr;
        void* map_                    = nullptr;
        size_t size_                  = 0;
        std::string temporary_;

    public:
        static constexpr size_t HEADER = 4096;
        SnapRefFile() = default;
        SnapRefFile(const SnapRefFile&) = delete;
        SnapRefFile& operator=(const SnapRefFile&) = delete;
        ~SnapRefFile() {
            if (buffer_) ggml_backend_buffer_free(buffer_);
            if (ctx_) ggml_free(ctx_);
#if defined(__linux__)
            if (map_) munmap(map_, size_);
            if (!temporary_.empty()) remove(temporary_.c_str());
#endif
        }
        size_t bytes() const { return size_; }

        static std::string header(const std::string& id, int layers, int64_t dim, int64_t len) {
            std::string h = "anima-snapref-kv/1 f16 " + std::to_string(layers) + " " + std::to_string(dim) + " " + std::to_string(len) + " " + id;
            h.resize(HEADER, '\0');
            return h;
        }

        bool open(const std::string& path, const std::string& id, const std::string& name, int layers, int64_t dim, int64_t len,
                  std::map<std::string, ggml_tensor*>& out) {
#if defined(__linux__)
            const size_t part = size_t(dim * len) * sizeof(ggml_fp16_t);
            const size_t want = HEADER + part * 2 * size_t(layers);
            const int fd      = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            struct stat st;
            if (fstat(fd, &st) != 0 || size_t(st.st_size) != want) {
                close(fd);
                return false;
            }
            void* p = mmap(nullptr, want, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (p == MAP_FAILED) return false;
            map_  = p;
            size_ = want;
            if (memcmp(p, header(id, layers, dim, len).data(), HEADER) != 0) return false;
            madvise(p, want, MADV_WILLNEED);
            auto* base = static_cast<uint8_t*>(p) + HEADER;
            ctx_       = ggml_init({ggml_tensor_overhead() * (size_t(layers) * 2 + 8), nullptr, true});
            buffer_    = ggml_backend_cpu_buffer_from_ptr(base, want - HEADER);
            if (!ctx_ || !buffer_) return false;
            size_t pos = 0;
            for (int b = 0; b < layers; ++b) {
                for (const char* s : {".k", ".v"}) {
                    auto* t = ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, dim, len);
                    if (ggml_backend_tensor_alloc(buffer_, t, base + pos) != GGML_STATUS_SUCCESS) return false;
                    out[name + "." + std::to_string(b) + s] = t;
                    pos += part;
                }
            }
            return true;
#else
            return false;
#endif
        }

        // Create a single private staging file in the exact canonical layout.
        // All graph destinations remain backed by this mapping. Never publish
        // until the reference graph has succeeded and all outputs were scheduled.
        bool create_direct(const std::string& path, const std::string& id,
                           const std::string& name, int layers, int64_t dim, int64_t len,
                           std::map<std::string, ggml_tensor*>& out) {
#if defined(__linux__)
            if (ctx_ || buffer_ || map_ || !temporary_.empty() || !out.empty() ||
                layers <= 0 || layers > 64 || dim <= 0 || dim > 65536 || len <= 0 || len > 65536)
                return false;
            // Bound the 64-bit product before narrowing even on 32-bit Linux.
            constexpr uint64_t cap = uint64_t(256) << 20;
            const uint64_t part64 = uint64_t(dim) * uint64_t(len) * sizeof(ggml_fp16_t);
            if (!part64 || part64 > (cap - HEADER) / (2 * uint64_t(layers))) return false;
            const size_t part = static_cast<size_t>(part64);
            const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
            if (alignment == 0 || HEADER % alignment || part % alignment) return false;
            const size_t want = HEADER + part * 2 * size_t(layers);
            // Allocate the path string before opening the fd. mkstemp makes an
            // exclusive private file; on failure no path is ours to unlink.
            temporary_ = path + ".tmpXXXXXX";
            const int fd = mkstemp(temporary_.data());
            if (fd < 0) {
                temporary_.clear();
                return false;
            }
            struct statfs filesystem;
            // Inspect the actual opened file, not the suggested cache directory.
            if (fstatfs(fd, &filesystem) != 0 || filesystem.f_type == TMPFS_MAGIC ||
                filesystem.f_type == RAMFS_MAGIC ||
                posix_fallocate(fd, 0, static_cast<off_t>(want)) != 0) {
                close(fd);
                return false;
            }
            void* p = mmap(nullptr, want, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (p == MAP_FAILED) return false;
            map_ = p;
            size_ = want;
            const auto h = header(id, layers, dim, len);
            memcpy(p, h.data(), HEADER);
            auto* base = static_cast<uint8_t*>(p) + HEADER;
            ctx_ = ggml_init({ggml_tensor_overhead() * (size_t(layers) * 2 + 8), nullptr, true});
            buffer_ = ggml_backend_cpu_buffer_from_ptr(base, want - HEADER);
            if (!ctx_ || !buffer_) return false;
            std::map<std::string, ggml_tensor*> destinations;
            size_t pos = 0;
            for (int b = 0; b < layers; ++b) {
                for (const char* suffix : {".k", ".v"}) {
                    auto* t = ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, dim, len);
                    if (!t || ggml_backend_tensor_alloc(buffer_, t, base + pos) != GGML_STATUS_SUCCESS) return false;
                    destinations.emplace(name + "." + std::to_string(b) + suffix, t);
                    pos += part;
                }
            }
            out.swap(destinations);  // no partial pointers escape on failure
            return true;
#else
            (void) path; (void) id; (void) name; (void) layers; (void) dim; (void) len; (void) out;
            return false;
#endif
        }

        bool commit_direct(const std::string& path) {
#if defined(__linux__)
            if (temporary_.empty() || !map_ || msync(map_, size_, MS_SYNC) != 0 ||
                mprotect(map_, size_, PROT_READ) != 0) return false;
            if (rename(temporary_.c_str(), path.c_str()) != 0) return false;
            temporary_.clear();
            return true;
#else
            (void) path;
            return false;
#endif
        }

        // Written under another name first, so that an interrupted run never leaves a broken file.
        template <typename Get>
        static bool save(const std::string& path, const std::string& id, int layers, int64_t dim, int64_t len, Get get) {
#if defined(__linux__)
            const std::string tmp = path + ".tmp" + std::to_string(getpid());
            FILE* f               = fopen(tmp.c_str(), "wb");
            if (!f) return false;
            const std::string h = header(id, layers, dim, len);
            bool ok             = fwrite(h.data(), 1, h.size(), f) == h.size();
            std::vector<uint8_t> raw(size_t(dim * len) * sizeof(ggml_fp16_t));
            for (int b = 0; ok && b < layers; ++b) {
                for (const char* s : {".k", ".v"}) {
                    ggml_tensor* t = get(std::to_string(b) + s);
                    ok             = ok && t != nullptr && ggml_nbytes(t) == raw.size();
                    if (!ok) break;
                    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                    ok = fwrite(raw.data(), 1, raw.size(), f) == raw.size();
                }
            }
            ok = (fclose(f) == 0) && ok;
            ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
            if (!ok) remove(tmp.c_str());
            return ok;
#else
            return false;
#endif
        }
    };

    // Reads the matrices one tensor at a time from the safetensors file (never the whole file), so the large
    // reference LoRA can be loaded for the reference pass and dropped right after it.
    class SnapRefAdapter {
    public:
        struct Entry {
            std::string dtype;
            std::vector<int64_t> shape;
            uint64_t begin = 0, end = 0;
        };

        std::string path;
        nlohmann::json meta;
        int ref_t = 10;
        std::vector<std::string> modes;
        std::map<std::string, Entry> entries;
        uint64_t data_start = 0;

        bool open(const std::string& file) {
            path = file;
            std::ifstream in(file, std::ios::binary);
            if (!in) {
                LOG_ERROR("SnapRef: cannot open %s", file.c_str());
                return false;
            }
            uint64_t header_size = 0;
            in.read(reinterpret_cast<char*>(&header_size), 8);
            if (!in || header_size == 0 || header_size > (64ull << 20)) {
                LOG_ERROR("SnapRef: %s is not a safetensors file", file.c_str());
                return false;
            }
            std::string header(header_size, '\0');
            in.read(header.data(), header_size);
            if (!in) {
                LOG_ERROR("SnapRef: %s is truncated", file.c_str());
                return false;
            }
            data_start = 8 + header_size;
            nlohmann::json j;
            try {
                j = nlohmann::json::parse(header);
            } catch (const std::exception& e) {
                LOG_ERROR("SnapRef: bad safetensors header in %s: %s", file.c_str(), e.what());
                return false;
            }
            std::string meta_text;
            if (j.contains("__metadata__")) {
                const auto& md = j["__metadata__"];
                if (md.contains("snapref")) {
                    meta_text = md["snapref"].get<std::string>();
                } else if (md.contains("anima_ref_kv")) {
                    meta_text = md["anima_ref_kv"].get<std::string>();
                }
            }
            try {
                meta = meta_text.empty() ? nlohmann::json::object() : nlohmann::json::parse(meta_text);
            } catch (const std::exception&) {
                meta = nlohmann::json::object();
            }
            if (meta.value("format", std::string()) != "anima_ref_kv/1") {
                LOG_ERROR("SnapRef: %s is not a SnapRef adapter (anima_ref_kv/1)", file.c_str());
                return false;
            }
            ref_t = meta.value("ref_t", 10);
            modes.clear();
            if (meta.contains("modes")) {
                for (const auto& m : meta["modes"]) {
                    modes.push_back(m.get<std::string>());
                }
            } else {
                modes.push_back("cs");
            }
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (it.key() == "__metadata__") {
                    continue;
                }
                Entry e;
                e.dtype = it.value()["dtype"].get<std::string>();
                for (const auto& d : it.value()["shape"]) {
                    e.shape.push_back(d.get<int64_t>());
                }
                e.begin = it.value()["data_offsets"][0].get<uint64_t>();
                e.end   = it.value()["data_offsets"][1].get<uint64_t>();
                entries.emplace(it.key(), std::move(e));
            }
            return true;
        }

        bool has(const std::string& name) const {
            return entries.count(name) != 0;
        }

        // Tensor as float32 (bf16 / f16 / f32; an FP8 file is not supported).
        bool read_f32(const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) const {
            auto it = entries.find(name);
            if (it == entries.end()) {
                return false;
            }
            const auto& e = it->second;
            int64_t n     = 1;
            for (auto d : e.shape) {
                n *= d;
            }
            const size_t bytes = static_cast<size_t>(e.end - e.begin);
            std::vector<uint8_t> raw(bytes);
            std::ifstream in(path, std::ios::binary);
            in.seekg(static_cast<std::streamoff>(data_start + e.begin));
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
            if (!in) {
                LOG_ERROR("SnapRef: cannot read %s", name.c_str());
                return false;
            }
            out.resize(static_cast<size_t>(n));
            if (e.dtype == "F32" && bytes == size_t(n) * 4) {
                memcpy(out.data(), raw.data(), bytes);
            } else if (e.dtype == "BF16" && bytes == size_t(n) * 2) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(raw.data()), out.data(), n);
            } else if (e.dtype == "F16" && bytes == size_t(n) * 2) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()), out.data(), n);
            } else {
                LOG_ERROR("SnapRef: %s has dtype %s, which this build does not read (use the bf16 adapter)", name.c_str(), e.dtype.c_str());
                return false;
            }
            if (shape) {
                *shape = e.shape;
            }
            return true;
        }

        int mode_row(const std::string& mode) const {
            for (size_t i = 0; i < modes.size(); ++i) {
                if (modes[i] == mode) {
                    return static_cast<int>(i);
                }
            }
            return -1;
        }
    };

    // LoRA matrices of one stream ("ref" or "tgt") for every block, in a CPU buffer of their own.
    class SnapRefStreamWeights {
    public:
        std::vector<SnapRefBlockLora> blocks;
        ggml_tensor* mode_embed = nullptr;  // [hidden] row of the mode (ref stream only)
        size_t bytes            = 0;

        ~SnapRefStreamWeights() { release(); }

        void release() {
            if (buffer_) {
                ggml_backend_buffer_free(buffer_);
                buffer_ = nullptr;
            }
            if (ctx_) {
                ggml_free(ctx_);
                ctx_ = nullptr;
            }
            blocks.clear();
            mode_embed = nullptr;
            bytes      = 0;
        }

        bool loaded() const { return buffer_ != nullptr; }

        // type: GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 or GGML_TYPE_Q8_0.
        bool load(const SnapRefAdapter& adapter, const std::string& stream, int num_blocks, ggml_type type, int mode_row, int n_threads = 1) {
            release();
            static const std::vector<std::pair<std::string, SnapRefLora SnapRefBlockLora::*>> targets = {
                {"self_attn.q_proj", &SnapRefBlockLora::self_q},
                {"self_attn.k_proj", &SnapRefBlockLora::self_k},
                {"self_attn.v_proj", &SnapRefBlockLora::self_v},
                {"self_attn.output_proj", &SnapRefBlockLora::self_o},
                {"cross_attn.q_proj", &SnapRefBlockLora::cross_q},
                {"cross_attn.output_proj", &SnapRefBlockLora::cross_o},
                {"mlp.layer1", &SnapRefBlockLora::mlp1},
                {"mlp.layer2", &SnapRefBlockLora::mlp2},
            };
            struct Pending {
                ggml_tensor* tensor;
                std::string name;
            };
            std::vector<Pending> pending;
            const size_t n_tensors = size_t(num_blocks) * targets.size() * 2 + 1;
            ggml_init_params params{ggml_tensor_overhead() * (n_tensors + 8), nullptr, true};
            ctx_ = ggml_init(params);
            blocks.assign(num_blocks, SnapRefBlockLora{});
            int found = 0;
            for (int b = 0; b < num_blocks; ++b) {
                for (const auto& [module, field] : targets) {
                    const std::string root = "anima_ref_kv." + stream + ".blocks." + std::to_string(b) + "." + module + ".";
                    auto dit               = adapter.entries.find(root + "lora_down");
                    auto uit               = adapter.entries.find(root + "lora_up");
                    if (dit == adapter.entries.end() || uit == adapter.entries.end()) {
                        continue;
                    }
                    const auto& ds = dit->second.shape;  // [rank, in]
                    const auto& us = uit->second.shape;  // [out, rank]
                    if (ds.size() != 2 || us.size() != 2 || ds[0] != us[1]) {
                        LOG_ERROR("SnapRef: bad LoRA shape at %s", root.c_str());
                        return false;
                    }
                    ggml_type t_down = type, t_up = type;
                    if (ggml_is_quantized(type)) {
                        if (ds[1] % ggml_blck_size(type) != 0) t_down = GGML_TYPE_F16;
                        if (us[1] % ggml_blck_size(type) != 0) t_up = GGML_TYPE_F16;
                    }
                    SnapRefLora& l = blocks[b].*field;
                    l.down         = ggml_new_tensor_2d(ctx_, t_down, ds[1], ds[0]);
                    l.up           = ggml_new_tensor_2d(ctx_, t_up, us[1], us[0]);
                    std::vector<float> alpha;
                    if (adapter.read_f32(root + "alpha", alpha) && !alpha.empty()) {
                        l.scale = alpha[0] / float(ds[0]);
                    }
                    pending.push_back({l.down, root + "lora_down"});
                    pending.push_back({l.up, root + "lora_up"});
                    ++found;
                }
            }
            if (found == 0) {
                LOG_ERROR("SnapRef: %s has no '%s' LoRA", adapter.path.c_str(), stream.c_str());
                release();
                return false;
            }
            if (mode_row >= 0 && adapter.has("anima_ref_kv.mode_embed")) {
                const auto& s = adapter.entries.at("anima_ref_kv.mode_embed").shape;
                if (s.size() == 2 && mode_row < s[0]) {
                    mode_embed = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, s[1]);
                }
            }
            buffer_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_cpu_buffer_type());
            if (!buffer_) {
                LOG_ERROR("SnapRef: out of memory for the %s LoRA", stream.c_str());
                release();
                return false;
            }
            bytes = ggml_backend_buffer_get_size(buffer_);
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            const auto convert = [&] {
                std::vector<float> values;
                std::vector<uint8_t> converted;
                for (size_t i; ok && (i = next++) < pending.size();) {
                    const auto& p = pending[i];
                    if (!adapter.read_f32(p.name, values)) {
                        ok = false;
                        return;
                    }
                    const int64_t ne0 = p.tensor->ne[0], ne1 = p.tensor->ne[1];
                    converted.resize(ggml_nbytes(p.tensor));
                    switch (p.tensor->type) {
                        case GGML_TYPE_F32:
                            memcpy(converted.data(), values.data(), converted.size());
                            break;
                        case GGML_TYPE_F16:
                            ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t*>(converted.data()), ne0 * ne1);
                            break;
                        case GGML_TYPE_BF16:
                            ggml_fp32_to_bf16_row(values.data(), reinterpret_cast<ggml_bf16_t*>(converted.data()), ne0 * ne1);
                            break;
                        default:
                            ggml_quantize_chunk(p.tensor->type, values.data(), converted.data(), 0, ne1, ne0, nullptr);
                            break;
                    }
                    ggml_backend_tensor_set(p.tensor, converted.data(), 0, converted.size());
                }
            };
            std::vector<std::thread> helpers;  // every one of them needs up to 7 MB
            for (int i = 1; i < std::min(n_threads, 8); i++) helpers.emplace_back(convert);
            convert();
            for (auto& t : helpers) t.join();
            if (!ok) {
                release();
                return false;
            }
            if (mode_embed) {
                std::vector<float> values;
                std::vector<int64_t> shape;
                if (!adapter.read_f32("anima_ref_kv.mode_embed", values, &shape)) {
                    release();
                    return false;
                }
                ggml_backend_tensor_set(mode_embed, values.data() + size_t(mode_row) * shape[1], 0, ggml_nbytes(mode_embed));
            }
            return true;
        }

    private:
        ggml_context* ctx_              = nullptr;
        ggml_backend_buffer_t buffer_   = nullptr;
    };

}  // namespace Anima

#endif  // __SD_MODEL_DIFFUSION_ANIMA_SNAPREF_HPP__
