#ifndef __SD_MODEL_DIFFUSION_ANIMA_LOWMEM_HPP__
#define __SD_MODEL_DIFFUSION_ANIMA_LOWMEM_HPP__

// Low-memory sampling for Anima on the CPU with --mmap.
//  1. The LLM adapter and the adaLN modulations do not depend on the image: they are computed once, before the first
//     step, and their weights are given back to the system.
//  2. When the blocks do not fit in the memory that is left, the kernel's LRU would drop every page just before it is
//     needed again (the blocks are read in a cycle). Instead, a few blocks are streamed (read ahead, dropped after use)
//     and the others stay in memory, so that a step reads from the disk only what does not fit.
// SD_ANIMA_LOWMEM=0 turns it off. SD_ANIMA_RAM_MB=N sets the memory for the blocks (default: from MemAvailable).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif
#endif

#include "core/tensor.hpp"
#include "core/util.h"
#include "ggml.h"

namespace Anima {
    // the timesteps of the run about to start, filled in by the sampler
    inline std::vector<float>& lowmem_schedule() {
        static std::vector<float> timesteps;
        return timesteps;
    }

    struct LowMemStream {
        struct Tag {
            LowMemStream* self;
            int block;
        };
        std::vector<std::vector<ggml_tensor*>> weights;  // per block; they are mapped only when the first step starts
        std::vector<int> next;                                      // per block: the block to read ahead after it, or -1
        std::vector<char> streamed;
        std::vector<Tag> tags;
        bool on = false;

        bool active() const { return on; }
        void* tag(int block) { return &tags[block]; }

        static void advise(const std::vector<ggml_tensor*>& tensors, int advice) {
#if defined(__linux__)
            const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
            for (const ggml_tensor* t : tensors) {
                if (t->data == nullptr) continue;
                uintptr_t a = reinterpret_cast<uintptr_t>(t->data), b = a + ggml_nbytes(t);
                a = advice == MADV_WILLNEED ? a / page * page : (a + page - 1) / page * page;  // never drop a neighbour's page
                b = advice == MADV_WILLNEED ? (b + page - 1) / page * page : b / page * page;
                if (b > a) madvise(reinterpret_cast<void*>(a), b - a, advice);
            }
#endif
        }

        static void after_block(ggml_tensor*, const ggml_tensor*, int ith, int, void* userdata) {
            if (ith != 0) return;
#if defined(__linux__)
            auto* t = static_cast<Tag*>(userdata);
            auto& s = *t->self;
            if (s.streamed[t->block]) advise(s.weights[t->block], MADV_PAGEOUT);
            if (s.next[t->block] >= 0) advise(s.weights[s.next[t->block]], MADV_WILLNEED);
#endif
        }
    };

    struct LowMemState {
        static constexpr size_t ROOMY = size_t(2) << 30;  // with this much to spare nothing is given back

        std::unordered_map<uint64_t, sd::Tensor<float>> contexts;
        std::unordered_map<uint64_t, sd::Tensor<float>> sinks;  // of the padding left out of a context
        std::map<float, sd::Tensor<float>> tables;
        LowMemStream stream;

        static bool enabled() {
            static const bool on = [] {
                const char* e = std::getenv("SD_ANIMA_LOWMEM");
                return e == nullptr || std::string(e) != "0";
            }();
            return on;
        }

        static uint64_t digest(const void* data, size_t bytes, uint64_t h) {
            const auto* p = static_cast<const unsigned char*>(data);
            for (size_t i = 0; i < bytes; i++) h = (h ^ p[i]) * 1099511628211ull;
            return h;
        }

        static size_t available_mb() {
            if (const char* e = std::getenv("SD_ANIMA_RAM_MB")) return static_cast<size_t>(std::max(0, std::atoi(e)));
            size_t kb = 0;
            if (FILE* f = std::fopen("/proc/meminfo", "r")) {
                char line[128];
                while (std::fgets(line, sizeof(line), f)) {
                    if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
                }
                std::fclose(f);
            }
            if (kb == 0) return SIZE_MAX;
            const size_t mb = kb / 1024, reserve = 300;  // compute buffers and some room for the rest of the system
            return mb > reserve ? mb - reserve : 0;
        }

        void after_prepare(const std::map<std::string, ggml_tensor*>& params, int num_layers, size_t reserved_bytes = 0) {
#if defined(__linux__)
            std::vector<ggml_tensor*> once;
            stream          = LowMemStream();
            stream.weights.resize(num_layers);
            for (const auto& [name, t] : params) {
                if (t == nullptr) continue;
                const size_t b = name.find("blocks.");
                if (name.find("llm_adapter") != std::string::npos || name.find("t_embedder") != std::string::npos ||
                    name.find("adaln_modulation") != std::string::npos) {
                    once.push_back(t);
                } else if (b != std::string::npos) {
                    const int i = std::atoi(name.c_str() + b + 7);
                    if (i >= 0 && i < num_layers) stream.weights[i].push_back(t);
                }
            }
            size_t once_bytes = 0, total = 0, largest = 0;
            for (const auto* t : once) once_bytes += ggml_nbytes(t);
            for (const auto& b : stream.weights) {
                size_t n = 0;
                for (const auto* t : b) n += ggml_nbytes(t);
                total += n;
                largest = std::max(largest, n);
            }
            size_t avail = available_mb();
            // Only where memory is short: elsewhere the next image would have to read them from the disk again
            if (avail < SIZE_MAX / 1048576 && avail * 1048576 < total + ROOMY) LowMemStream::advise(once, MADV_PAGEOUT);
            if (avail < SIZE_MAX / 1048576) avail -= std::min(avail, reserved_bytes / 1048576);  // read in every step as well
            stream.streamed.assign(num_layers, 0);
            stream.next.assign(num_layers, -1);
            int n_stream = 0;
            if (largest > 0 && avail < SIZE_MAX / 1048576 && total > avail * 1048576) {
                // while streaming, two of the streamed blocks are in memory at a time
                const size_t over = total - avail * 1048576;
                n_stream          = std::min<int>(num_layers, int((over + largest - 1) / largest) + 2);
                for (int k = 0; k < n_stream; k++) stream.streamed[size_t(k) * num_layers / n_stream] = 1;
                // read a streamed block as soon as the one before it was used
                for (int i = 0; i < num_layers; i++) {
                    if (!stream.streamed[i]) continue;
                    int j = (i + 1) % num_layers;
                    while (!stream.streamed[j]) j = (j + 1) % num_layers;
                    stream.next[i] = j;
                }
                for (int i = 0; i < num_layers; i++) stream.tags.push_back({&stream, i});
                stream.on = true;
            }
            LOG_INFO("Anima low memory: %.0f MB computed once, %.0f MB for sampling, %d of %d blocks streamed",
                     once_bytes / 1048576.0, total / 1048576.0, n_stream, num_layers);
#endif
        }
    };
}  // namespace Anima

#endif  // __SD_MODEL_DIFFUSION_ANIMA_LOWMEM_HPP__
