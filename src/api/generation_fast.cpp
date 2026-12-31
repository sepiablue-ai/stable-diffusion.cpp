#include "api/generation_fast.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#endif

#include "core/util.h"

namespace fs = std::filesystem;

namespace sd::api {
    namespace {
        int align_to_32(int v) {
            return std::max(64, ((v + 16) / 32) * 32);
        }

        // Match Python's round() (round half to even) used by WebUI timing.py first_pass().
        int round_half_even_to_16(double v) {
            double q = v / 16.0;
            double f = std::floor(q);
            double d = q - f;
            int64_t r;
            if (d > 0.5) {
                r = static_cast<int64_t>(f) + 1;
            } else if (d < 0.5) {
                r = static_cast<int64_t>(f);
            } else {
                int64_t fi = static_cast<int64_t>(f);
                r          = (fi % 2 == 0) ? fi : fi + 1;
            }
            return static_cast<int>(std::max<int64_t>(1, r) * 16);
        }

        fs::path model_parent_dir(const ContextConfig& settings) {
            const char* p = settings.diffusion_model_path && *settings.diffusion_model_path
                                ? settings.diffusion_model_path
                                : settings.model_path;
            if (!p || !*p)
                return fs::path(".");
            fs::path parent = fs::path(p).parent_path();
            return parent.empty() ? fs::path(".") : parent;
        }

        fs::path executable_parent_dir() {
#if defined(__linux__)
            char buf[4096];
            ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
            if (len > 0) {
                buf[len] = '\0';
                fs::path parent = fs::path(buf).parent_path();
                if (!parent.empty())
                    return parent;
            }
#endif
            return {};
        }

        void apply_normal_fallback(FastModeResult& res, const ImageConfig& raw_image, const char* reason, bool anima = true) {
            LOG_INFO("--fast: falling back to normal mode (%s)", reason);
            res.unused_reason = reason;
            res.image         = raw_image;
            res.image.fast    = false;
            if (!anima)  // the two stages below are made for Anima
                return;
            const bool has_init_or_mask = raw_image.init_image.data != nullptr || raw_image.mask_image.data != nullptr;
            const int64_t px            = static_cast<int64_t>(raw_image.width) * static_cast<int64_t>(raw_image.height);
            if (!has_init_or_mask && px >= 500000) {
                const double ratio = std::max(0.5, std::sqrt(250000.0 / static_cast<double>(px)));
                if (ratio <= 0.95) {
                    res.fallback_sigmas                = {0.8f, 0.0f};
                    res.image.width                    = round_half_even_to_16(raw_image.width * ratio);
                    res.image.height                   = round_half_even_to_16(raw_image.height * ratio);
                    res.image.hires.enabled            = true;
                    res.image.hires.upscaler           = "latent";
                    res.image.hires.target_width       = raw_image.width;
                    res.image.hires.target_height      = raw_image.height;
                    res.image.hires.custom_sigmas      = res.fallback_sigmas.data();
                    res.image.hires.custom_sigmas_count = static_cast<int>(res.fallback_sigmas.size());
                }
            }
        }
    }  // namespace

    FastModeResult resolve_fast_mode(const GenerationContext& context,
                                     const ModelDefinition& definition,
                                     const ImageConfig& raw_image) {
        FastModeResult res;
        res.image = raw_image;
        if (!raw_image.fast)
            return res;

        // 1. Conflict check (raises dgl::Error -> clean 1-line stderr error, no 281-line CLI usage)
        if (raw_image.hires.enabled) {
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT,
                             "--fast cannot be used with --hires (remove --hires to use fast mode)");
        }

        // 2. Validate & align to nearest multiple of 32 (min 64)
        if (raw_image.width <= 0 || raw_image.height <= 0) {
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT,
                             "--fast requires positive width and height");
        }
        const int aligned_w  = align_to_32(raw_image.width);
        const int aligned_h  = align_to_32(raw_image.height);
        const int64_t pixels = static_cast<int64_t>(aligned_w) * static_cast<int64_t>(aligned_h);

        // 3. Upper bound check BEFORE fallback (prevents OOM even if Steppe is missing)
        if (pixels > 4200000) {
            throw dgl::Error(SD_STATUS_OUT_OF_RANGE,
                             "--fast target size (" + std::to_string(aligned_w) + "x" + std::to_string(aligned_h) +
                                 ") exceeds the maximum of 4,200,000 pixels");
        }

        // 4. Fallback checks
        if (definition.version != VERSION_ANIMA) {
            apply_normal_fallback(res, raw_image, "model is not Anima", false);
            return res;
        }
        if (raw_image.init_image.data != nullptr || raw_image.mask_image.data != nullptr) {
            apply_normal_fallback(res, raw_image, "init image or mask is set");
            return res;
        }
        const int min_px = raw_image.fast_min_pixels >= 0 ? raw_image.fast_min_pixels : 980000;
        if (pixels < min_px) {
            apply_normal_fallback(res, raw_image,
                                  ("size is below " + std::to_string(min_px) + " pixels").c_str());
            return res;
        }

        const fs::path mdir   = model_parent_dir(context.model.config.context);
        const fs::path steppe = mdir / "steppe-wan21.safetensors";
        if (!fs::is_regular_file(steppe)) {
            apply_normal_fallback(res, raw_image,
                                  ("steppe-wan21.safetensors not found in " + mdir.string() +
                                   "; run install.sh to download it")
                                      .c_str());
            return res;
        }

        // 5. Fast mode confirmed
        if (aligned_w != raw_image.width || aligned_h != raw_image.height) {
            LOG_INFO("--fast: drawing at %dx%d (aligned to multiple of 32)", aligned_w, aligned_h);
        }
        res.steppe_model_path              = steppe.string();
        res.image.width                    = aligned_w / 2;
        res.image.height                   = aligned_h / 2;
        res.image.hires.enabled            = true;
        res.image.hires.upscaler           = "model";
        res.image.hires.model_path         = res.steppe_model_path.c_str();
        res.image.hires.target_width       = aligned_w;
        res.image.hires.target_height      = aligned_h;
        res.image.hires.custom_sigmas      = nullptr;
        res.image.hires.custom_sigmas_count = 0;

        if (raw_image.face_fix) {
            fs::path lffd;
            const fs::path exe_dir = executable_parent_dir();
            if (!exe_dir.empty() && fs::is_regular_file(exe_dir / "lffd-anime-face.safetensors")) {
                lffd = exe_dir / "lffd-anime-face.safetensors";
            } else if (fs::is_regular_file(mdir / "lffd-anime-face.safetensors")) {
                lffd = mdir / "lffd-anime-face.safetensors";
            }
            if (!lffd.empty()) {
                res.face_detector_path  = lffd.string();
                res.face_max_area_ratio = 36864.0 / static_cast<double>(pixels);
                res.face_target_width   = aligned_w;
                res.face_target_height  = aligned_h;
            } else {
                LOG_WARN("--fast: lffd-anime-face.safetensors not found; continuing without face fix");
            }
        }
        return res;
    }
}
