#ifndef __SD_MODEL_UPSCALER_STEPPE_LATENT_UPSCALER_HPP__
#define __SD_MODEL_UPSCALER_STEPPE_LATENT_UPSCALER_HPP__

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/tensor.hpp"
#include "core/util.h"
#include "model/common/ggml_block.hpp"
#include "model_loader.h"

// Ported from TensorForger/ComfyUI-Steppe (MIT): Steppe Wan 2.1 latent upscaler (image / single-frame spatial 2x).

namespace SteppeWanUpsampler {
    constexpr int STEPPE_GRAPH_SIZE   = 16384;
    constexpr int LATENT_CHANNELS     = 16;
    constexpr int WINDOW_SIZE         = 8;
    constexpr int FREQUENCY_DIM       = 256;
    constexpr float SIGMA_SCALE       = 1000.0f;
    constexpr float HFF_SCALE         = 1000.0f;
    constexpr float GUIDANCE_SCALE    = 500.0f;
    constexpr float STUDENT_SIGMA     = 1.0f;
    constexpr float NOISE_SCALE       = 1.0f;

    static constexpr std::array<float, 16> RESIDUAL_STD_SPATIAL = {
        0.129f, 0.221f, 0.170f, 0.153f, 0.334f, 0.249f, 0.156f, 0.212f,
        0.141f, 0.161f, 0.131f, 0.228f, 0.207f, 0.338f, 0.140f, 0.214f,
    };

    struct SteppeWanConfig {
        int64_t width                 = 256;
        int64_t depth                 = 10;
        int64_t head_dim              = 64;
        int64_t mlp_hidden            = 1024;
        int64_t condition_dim         = 256;
        int64_t source_encoder_width  = 192;
        int64_t source_encoder_blocks = 2;
        bool guided                   = true;
        bool valid                    = false;

        static SteppeWanConfig detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                                   const std::string& prefix = "") {
            SteppeWanConfig cfg;
            std::string base = prefix;
            if (!base.empty() && base.back() != '.') {
                base += ".";
            }
            auto find_w = [&](const std::string& suffix) -> const TensorStorage* {
                auto it = tensor_storage_map.find(base + suffix);
                return it == tensor_storage_map.end() ? nullptr : &it->second;
            };

            const TensorStorage* in_conv = find_w("input_conv.weight");
            const TensorStorage* src_in  = find_w("source_encoder.input_conv.weight");
            const TensorStorage* cond_s  = find_w("conditioning.sigma_projection.0.weight");
            const TensorStorage* qnorm   = find_w("blocks.0.query_norm.weight");
            const TensorStorage* ff_in   = find_w("blocks.0.feed_forward_input.weight");
            if (!in_conv || !src_in || !cond_s || !qnorm || !ff_in) {
                LOG_ERROR("steppe wan upscaler: required weights missing under prefix '%s'", prefix.c_str());
                return cfg;
            }
            // Linear [out, in] -> ne[0]=in, ne[1]=out; Conv2d [out, in, kh, kw] -> ne[3]=out
            cfg.width                = in_conv->ne[3];
            cfg.source_encoder_width = src_in->ne[3];
            cfg.condition_dim        = cond_s->ne[1];
            cfg.head_dim             = qnorm->ne[0];
            cfg.mlp_hidden           = ff_in->ne[1];
            cfg.guided               = find_w("conditioning.guidance_projection.0.weight") != nullptr;

            int64_t d = 0;
            while (find_w("blocks." + std::to_string(d) + ".spatial_qkv.weight") != nullptr) {
                ++d;
            }
            cfg.depth = d;

            int64_t sb = 0;
            while (find_w("source_encoder.blocks." + std::to_string(sb) + ".conv_first.weight") != nullptr) {
                ++sb;
            }
            cfg.source_encoder_blocks = sb;
            cfg.valid                 = (cfg.width > 0 && cfg.depth > 0 && cfg.head_dim > 0 && cfg.mlp_hidden > 0);
            return cfg;
        }
    };

    inline std::vector<float> make_sinusoidal_embedding(float value, float scale) {
        const int half = FREQUENCY_DIM / 2;
        std::vector<float> out(FREQUENCY_DIM);
        for (int i = 0; i < half; ++i) {
            double freq   = std::exp(-std::log(10000.0) * double(i) / double(half));
            double angle  = double(value) * double(scale) * freq;
            out[i]        = static_cast<float>(std::sin(angle));
            out[half + i] = static_cast<float>(std::cos(angle));
        }
        return out;
    }

    inline int choose_norm_groups(int64_t channels) {
        int g = static_cast<int>(std::min<int64_t>(32, channels));
        while (g > 1 && (channels % g) != 0) {
            --g;
        }
        return g;
    }

    inline ggml_tensor* roll_dim1(ggml_context* ctx, ggml_tensor* x, int64_t shift) {
        const int64_t D = x->ne[0];
        const int64_t W = x->ne[1];
        const int64_t H = x->ne[2];
        const int64_t B = x->ne[3];
        int64_t s       = ((shift % W) + W) % W;
        if (s == 0) {
            return x;
        }
        // PyTorch roll(+s): output[i] = input[(i - s) mod W] -> first part is [W-s, W), second part is [0, W-s)
        int64_t split = W - s;
        ggml_tensor* p1 = ggml_view_4d(ctx, x, D, s, H, B, x->nb[1], x->nb[2], x->nb[3], split * x->nb[1]);
        ggml_tensor* p2 = ggml_view_4d(ctx, x, D, split, H, B, x->nb[1], x->nb[2], x->nb[3], 0);
        return ggml_concat(ctx, ggml_cont(ctx, p1), ggml_cont(ctx, p2), 1);
    }

    inline ggml_tensor* roll_dim2(ggml_context* ctx, ggml_tensor* x, int64_t shift) {
        const int64_t D = x->ne[0];
        const int64_t W = x->ne[1];
        const int64_t H = x->ne[2];
        const int64_t B = x->ne[3];
        int64_t s       = ((shift % H) + H) % H;
        if (s == 0) {
            return x;
        }
        int64_t split = H - s;
        ggml_tensor* p1 = ggml_view_4d(ctx, x, D, W, s, B, x->nb[1], x->nb[2], x->nb[3], split * x->nb[2]);
        ggml_tensor* p2 = ggml_view_4d(ctx, x, D, W, split, B, x->nb[1], x->nb[2], x->nb[3], 0);
        return ggml_concat(ctx, ggml_cont(ctx, p1), ggml_cont(ctx, p2), 2);
    }

    class ProjectionMLP : public GGMLBlock {
    public:
        ProjectionMLP(int64_t in_dim, int64_t out_dim) {
            blocks["0"] = std::make_shared<Linear>(in_dim, out_dim, true);
            blocks["2"] = std::make_shared<Linear>(out_dim, out_dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto l0 = std::dynamic_pointer_cast<Linear>(blocks["0"]);
            auto l2 = std::dynamic_pointer_cast<Linear>(blocks["2"]);
            x       = l0->forward(ctx, x);
            x       = ggml_silu(ctx->ggml_ctx, x);
            return l2->forward(ctx, x);
        }
    };

    class ConditioningEncoder : public GGMLBlock {
        int64_t cond_dim;
        bool guided;

    protected:
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["null_hff"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cond_dim);
        }

    public:
        ConditioningEncoder(int64_t condition_dim, bool is_guided)
            : cond_dim(condition_dim), guided(is_guided) {
            blocks["sigma_projection"] = std::make_shared<ProjectionMLP>(FREQUENCY_DIM, condition_dim);
            blocks["hff_projection"]   = std::make_shared<ProjectionMLP>(FREQUENCY_DIM, condition_dim);
            if (guided) {
                blocks["guidance_projection"] = std::make_shared<ProjectionMLP>(FREQUENCY_DIM, condition_dim);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* sigma_emb,
                             ggml_tensor* hff_emb,
                             bool use_hff,
                             ggml_tensor* guidance_emb) {
            auto sp   = std::dynamic_pointer_cast<ProjectionMLP>(blocks["sigma_projection"]);
            auto hp   = std::dynamic_pointer_cast<ProjectionMLP>(blocks["hff_projection"]);
            auto cond = sp->forward(ctx, sigma_emb);
            auto h_e  = use_hff ? hp->forward(ctx, hff_emb) : params["null_hff"];
            cond      = ggml_add(ctx->ggml_ctx, cond, h_e);
            if (guided && guidance_emb != nullptr) {
                auto gp = std::dynamic_pointer_cast<ProjectionMLP>(blocks["guidance_projection"]);
                cond    = ggml_add(ctx->ggml_ctx, cond, gp->forward(ctx, guidance_emb));
            }
            return ggml_rms_norm(ctx->ggml_ctx, cond, 1e-6f);
        }
    };

    class PlainResidualBlock : public GGMLBlock {
    public:
        PlainResidualBlock(int64_t channels) {
            int g                 = choose_norm_groups(channels);
            blocks["norm_first"]  = std::make_shared<GroupNorm>(g, channels, 1e-6f);
            blocks["conv_first"]  = std::make_shared<Conv2d>(channels, channels, std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
            blocks["norm_second"] = std::make_shared<GroupNorm>(g, channels, 1e-6f);
            blocks["conv_second"] = std::make_shared<Conv2d>(channels, channels, std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto n1 = std::dynamic_pointer_cast<GroupNorm>(blocks["norm_first"]);
            auto c1 = std::dynamic_pointer_cast<Conv2d>(blocks["conv_first"]);
            auto n2 = std::dynamic_pointer_cast<GroupNorm>(blocks["norm_second"]);
            auto c2 = std::dynamic_pointer_cast<Conv2d>(blocks["conv_second"]);
            auto h  = ggml_silu(ctx->ggml_ctx, n1->forward(ctx, x));
            h       = c1->forward(ctx, h);
            h       = ggml_silu(ctx->ggml_ctx, n2->forward(ctx, h));
            h       = c2->forward(ctx, h);
            return ggml_add(ctx->ggml_ctx, x, h);
        }
    };

    class SourceEncoder : public GGMLBlock {
        int64_t ch;
        int64_t n_blocks;

    public:
        SourceEncoder(int64_t channels, int64_t out_channels, int64_t num_blocks)
            : ch(channels), n_blocks(num_blocks) {
            blocks["input_conv"] = std::make_shared<Conv2d>(LATENT_CHANNELS, channels, std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
            for (int64_t i = 0; i < num_blocks; ++i) {
                blocks["blocks." + std::to_string(i)] = std::make_shared<PlainResidualBlock>(channels);
            }
            blocks["spatial_norm"]     = std::make_shared<GroupNorm>(choose_norm_groups(channels), channels, 1e-6f);
            blocks["spatial_upsample"] = std::make_shared<Conv2d>(channels, 4 * channels, std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
            blocks["output"]           = std::make_shared<Conv2d>(channels, out_channels, std::pair<int, int>{1, 1});
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            // x: [W_lr, H_lr, 16, 1]
            auto ic = std::dynamic_pointer_cast<Conv2d>(blocks["input_conv"]);
            auto h  = ic->forward(ctx, x);
            for (int64_t i = 0; i < n_blocks; ++i) {
                auto b = std::dynamic_pointer_cast<PlainResidualBlock>(blocks["blocks." + std::to_string(i)]);
                h      = b->forward(ctx, h);
            }
            auto sn = std::dynamic_pointer_cast<GroupNorm>(blocks["spatial_norm"]);
            auto su = std::dynamic_pointer_cast<Conv2d>(blocks["spatial_upsample"]);
            h       = ggml_silu(ctx->ggml_ctx, sn->forward(ctx, h));
            h       = su->forward(ctx, h);  // [W_lr, H_lr, 4*ch, 1]

            // PixelShuffle(2): [W, H, 4*ch, 1] -> [2*W, 2*H, ch, 1]
            const int64_t W = h->ne[0];
            const int64_t H = h->ne[1];
            h               = ggml_reshape_4d(ctx->ggml_ctx, h, W, H, 2, 2 * ch);
            h               = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, h, 1, 2, 0, 3));  // [2(rw), W, H, 2*ch]
            h               = ggml_reshape_4d(ctx->ggml_ctx, h, 2 * W, H, 2, ch);
            h               = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, h, 0, 2, 1, 3));  // [2*W, 2(rh), H, ch]
            h               = ggml_reshape_4d(ctx->ggml_ctx, h, 2 * W, 2 * H, ch, 1);

            auto out = std::dynamic_pointer_cast<Conv2d>(blocks["output"]);
            return out->forward(ctx, h);  // [2*W, 2*H, out_channels, 1]
        }
    };

    // Depthwise 3x3 on channels-last tokens. Conv2d_grouped goes through im2col, which needs nine copies of the feature map.
    class DepthwiseConv : public Conv2d_grouped {
    public:
        using Conv2d_grouped::Conv2d_grouped;

        ggml_tensor* forward_tokens(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto g           = ctx->ggml_ctx;
            const int64_t c  = x->ne[0];
            const int64_t kw = kernel_size.second;
            const int64_t kh = kernel_size.first;
            auto kernel      = ggml_reshape_4d(g, ggml_cast(g, params["weight"], GGML_TYPE_F32), kw, kh, c, 1);
            kernel           = ggml_cont(g, ggml_permute(g, kernel, 1, 2, 0, 3));               // [c, kw, kh]
            kernel           = ggml_permute(g, ggml_reshape_4d(g, kernel, 1, c, kw, kh), 2, 3, 0, 1);  // [kw, kh, 1, c], channels first in memory
            auto h           = ggml_conv_2d_dw_direct(g, kernel, ggml_permute(g, x, 2, 0, 1, 3), 1, 1, padding.second, padding.first, 1, 1);
            return ggml_add(g, ggml_permute(g, h, 1, 2, 0, 3), params["bias"]);
        }
    };

    class TransformerBlock : public GGMLBlock {
        int64_t dim;
        int64_t head_dim;
        int64_t heads;
        int64_t mlp_hidden;
        int64_t shift;

    protected:
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["relative_bias"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (2 * WINDOW_SIZE - 1) * (2 * WINDOW_SIZE - 1), heads);
        }

    public:
        TransformerBlock(const SteppeWanConfig& cfg, bool do_shift)
            : dim(cfg.width),
              head_dim(cfg.head_dim),
              heads(cfg.width / cfg.head_dim),
              mlp_hidden(cfg.mlp_hidden),
              shift(do_shift ? WINDOW_SIZE / 2 : 0) {
            blocks["modulation.1"]        = std::make_shared<Linear>(cfg.condition_dim, 9 * dim, true);
            blocks["spatial_qkv"]         = std::make_shared<Linear>(dim, 3 * dim, true);
            blocks["spatial_output"]      = std::make_shared<Linear>(dim, dim, true);
            blocks["query_norm"]          = std::make_shared<RMSNorm>(head_dim, 1e-6f, true);
            blocks["key_norm"]            = std::make_shared<RMSNorm>(head_dim, 1e-6f, true);
            blocks["feed_forward_input"]  = std::make_shared<Linear>(dim, mlp_hidden, true);
            blocks["feed_forward_conv"]   = std::make_shared<DepthwiseConv>(mlp_hidden, mlp_hidden, static_cast<int>(mlp_hidden),
                                                                           std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
            blocks["feed_forward_output"] = std::make_shared<Linear>(mlp_hidden, dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* tokens,
                             ggml_tensor* cond,
                             ggml_tensor* rel_idx_i32,
                             ggml_tensor* shift_mask_f32) {
            // tokens: [D, W, H, 1], cond: [D_c]
            auto mod_lin = std::dynamic_pointer_cast<Linear>(blocks["modulation.1"]);
            auto mod     = mod_lin->forward(ctx, ggml_silu(ctx->ggml_ctx, cond));  // [9*D]

            auto slice_mod = [&](int idx) -> ggml_tensor* {
                auto v = ggml_view_1d(ctx->ggml_ctx, mod, dim, static_cast<size_t>(idx) * dim * mod->nb[0]);
                return ggml_reshape_4d(ctx->ggml_ctx, ggml_cont(ctx->ggml_ctx, v), dim, 1, 1, 1);
            };
            auto shift_a = slice_mod(0);
            auto scale_a = slice_mod(1);
            auto gate_a  = slice_mod(2);
            auto shift_f = slice_mod(6);
            auto scale_f = slice_mod(7);
            auto gate_f  = slice_mod(8);

            const int64_t W  = tokens->ne[1];
            const int64_t H  = tokens->ne[2];
            const int64_t nc = W / WINDOW_SIZE;
            const int64_t nr = H / WINDOW_SIZE;
            const int64_t nw = nc * nr;
            const int64_t wt = WINDOW_SIZE * WINDOW_SIZE;

            // --- Spatial (Shifted) Window Attention ---
            ggml_tensor* x_in = tokens;
            if (shift > 0) {
                x_in = roll_dim1(ctx->ggml_ctx, x_in, -shift);
                x_in = roll_dim2(ctx->ggml_ctx, x_in, -shift);
            }
            ggml_tensor* h = ggml_ext_modulate(ctx, ggml_norm(ctx->ggml_ctx, x_in, 1e-6f), shift_a, scale_a);

            auto qkv_lin = std::dynamic_pointer_cast<Linear>(blocks["spatial_qkv"]);
            auto qkv     = qkv_lin->forward(ctx, h);  // [3*D, W, H, 1]

            // Window partition: [3*D, W, H, 1] -> [3*D, 64, nw, 1]
            qkv = ggml_reshape_4d(ctx->ggml_ctx, qkv, 3 * dim, WINDOW_SIZE, nc, H);
            qkv = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, qkv, 0, 1, 3, 2));  // [3*D, 8(wx), H, nc]
            qkv = ggml_reshape_4d(ctx->ggml_ctx, qkv, 3 * dim * WINDOW_SIZE, WINDOW_SIZE, nr, nc);
            qkv = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, qkv, 0, 1, 3, 2));  // [3*D*8, 8(wy), nc, nr]
            qkv = ggml_reshape_4d(ctx->ggml_ctx, qkv, 3 * dim, wt, nw, 1);

            auto get_qkv = [&](int part) -> ggml_tensor* {
                auto v = ggml_view_4d(ctx->ggml_ctx, qkv, dim, wt, nw, 1,
                                      qkv->nb[1], qkv->nb[2], qkv->nb[3],
                                      static_cast<size_t>(part) * dim * qkv->nb[0]);
                v = ggml_cont(ctx->ggml_ctx, v);
                v = ggml_reshape_4d(ctx->ggml_ctx, v, head_dim, heads, wt, nw);
                return ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, v, 0, 2, 1, 3));  // [head_dim, wt, heads, nw]
            };
            auto qn = std::dynamic_pointer_cast<RMSNorm>(blocks["query_norm"]);
            auto kn = std::dynamic_pointer_cast<RMSNorm>(blocks["key_norm"]);
            auto q  = qn->forward(ctx, get_qkv(0));
            auto k  = kn->forward(ctx, get_qkv(1));
            auto v  = get_qkv(2);

            // Relative position bias: [225, heads] -> transpose [heads, 225] -> get_rows [heads, 4096] -> [64(k), 64(q), heads, 1]
            auto rb_t = ggml_cont(ctx->ggml_ctx, ggml_transpose(ctx->ggml_ctx, params["relative_bias"]));
            auto bias = ggml_get_rows(ctx->ggml_ctx, rb_t, rel_idx_i32);  // [heads, 4096]
            bias      = ggml_cont(ctx->ggml_ctx, ggml_transpose(ctx->ggml_ctx, bias));  // [4096, heads]
            bias      = ggml_reshape_4d(ctx->ggml_ctx, bias, wt, wt, heads, 1);
            if (shift > 0 && shift_mask_f32 != nullptr) {
                bias = ggml_add(ctx->ggml_ctx, ggml_repeat(ctx->ggml_ctx, bias, ggml_new_tensor_4d(ctx->ggml_ctx, GGML_TYPE_F32, wt, wt, heads, nw)), shift_mask_f32);
            }

            // Attention: scores = (Q @ K^T) / sqrt(d) + bias -> softmax -> @ V
            auto scores = ggml_mul_mat(ctx->ggml_ctx, k, q);  // [wt(k), wt(q), heads, nw]
            scores      = ggml_scale(ctx->ggml_ctx, scores, 1.0f / std::sqrt(static_cast<float>(head_dim)));
            scores      = ggml_add(ctx->ggml_ctx, scores, bias);
            auto probs  = ggml_soft_max(ctx->ggml_ctx, scores);
            auto v_t    = ggml_cont(ctx->ggml_ctx, ggml_transpose(ctx->ggml_ctx, v));  // [wt(k), head_dim, heads, nw]
            auto att    = ggml_mul_mat(ctx->ggml_ctx, v_t, probs);                     // [head_dim, wt(q), heads, nw]
            att         = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, att, 0, 2, 1, 3));  // [head_dim, heads, wt, nw]
            att         = ggml_reshape_4d(ctx->ggml_ctx, att, dim, wt, nw, 1);

            auto out_lin = std::dynamic_pointer_cast<Linear>(blocks["spatial_output"]);
            att          = out_lin->forward(ctx, att);

            // Window merge: [D, 64, nw, 1] -> [D, W, H, 1]
            att = ggml_reshape_4d(ctx->ggml_ctx, att, dim * WINDOW_SIZE, WINDOW_SIZE, nc, nr);
            att = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, att, 0, 1, 3, 2));  // [D*8, 8(wy), nr, nc]
            att = ggml_reshape_4d(ctx->ggml_ctx, att, dim, WINDOW_SIZE, H, nc);
            att = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, att, 0, 1, 3, 2));  // [D, 8(wx), nc, H]
            att = ggml_reshape_4d(ctx->ggml_ctx, att, dim, W, H, 1);

            if (shift > 0) {
                att = roll_dim1(ctx->ggml_ctx, att, shift);
                att = roll_dim2(ctx->ggml_ctx, att, shift);
            }
            tokens = ggml_add(ctx->ggml_ctx, tokens, ggml_mul(ctx->ggml_ctx, att, gate_a));

            // --- Feed Forward (Linear -> Depthwise Conv 3x3 -> GELU -> Linear) ---
            auto ff_h  = ggml_ext_modulate(ctx, ggml_norm(ctx->ggml_ctx, tokens, 1e-6f), shift_f, scale_f);
            auto ff_in = std::dynamic_pointer_cast<Linear>(blocks["feed_forward_input"]);
            auto ff_c  = std::dynamic_pointer_cast<DepthwiseConv>(blocks["feed_forward_conv"]);
            auto ff_o  = std::dynamic_pointer_cast<Linear>(blocks["feed_forward_output"]);

            ff_h = ff_in->forward(ctx, ff_h);                // [F, W, H, 1]
            ff_h = ff_c->forward_tokens(ctx, ff_h);          // [F, W, H, 1]
            ff_h = ggml_gelu_inplace(ctx->ggml_ctx, ff_h);
            ff_h = ff_o->forward(ctx, ff_h);                                                  // [D, W, H, 1]

            tokens = ggml_add(ctx->ggml_ctx, tokens, ggml_mul(ctx->ggml_ctx, ff_h, gate_f));
            return tokens;
        }
    };

    class SteppeWanNet : public GGMLBlock {
        SteppeWanConfig cfg;

    public:
        explicit SteppeWanNet(const SteppeWanConfig& config)
            : cfg(config) {
            blocks["conditioning"]       = std::make_shared<ConditioningEncoder>(cfg.condition_dim, cfg.guided);
            blocks["frame_projection"]   = std::make_shared<ProjectionMLP>(FREQUENCY_DIM, cfg.width);
            blocks["input_conv"]         = std::make_shared<Conv2d>(2 * LATENT_CHANNELS, cfg.width, std::pair<int, int>{3, 3}, std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
            blocks["source_encoder"]     = std::make_shared<SourceEncoder>(cfg.source_encoder_width, cfg.width, cfg.source_encoder_blocks);
            for (int64_t i = 0; i < cfg.depth; ++i) {
                blocks["blocks." + std::to_string(i)] = std::make_shared<TransformerBlock>(cfg, (i % 2) == 1);
            }
            blocks["output_modulation.1"] = std::make_shared<Linear>(cfg.condition_dim, 2 * cfg.width, true);
            blocks["output"]              = std::make_shared<Linear>(cfg.width, LATENT_CHANNELS, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* latents_src,
                             ggml_tensor* stacked,
                             ggml_tensor* sigma_emb,
                             ggml_tensor* hff_emb,
                             bool use_hff,
                             ggml_tensor* guidance_emb,
                             ggml_tensor* frame_emb_in,
                             ggml_tensor* rel_idx_i32,
                             ggml_tensor* shift_mask_f32) {
            auto cond_enc   = std::dynamic_pointer_cast<ConditioningEncoder>(blocks["conditioning"]);
            auto frame_proj = std::dynamic_pointer_cast<ProjectionMLP>(blocks["frame_projection"]);
            auto in_conv    = std::dynamic_pointer_cast<Conv2d>(blocks["input_conv"]);
            auto src_enc    = std::dynamic_pointer_cast<SourceEncoder>(blocks["source_encoder"]);

            auto cond      = cond_enc->forward(ctx, sigma_emb, hff_emb, use_hff, guidance_emb);  // [D_c]
            auto frame_emb = frame_proj->forward(ctx, frame_emb_in);                              // [D]
            frame_emb      = ggml_reshape_4d(ctx->ggml_ctx, frame_emb, cfg.width, 1, 1, 1);

            auto feat_in  = in_conv->forward(ctx, stacked);      // [W_hr, H_hr, D, 1]
            auto feat_src = src_enc->forward(ctx, latents_src);  // [W_hr, H_hr, D, 1]
            auto tokens   = ggml_add(ctx->ggml_ctx, feat_in, feat_src);
            tokens        = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, tokens, 1, 2, 0, 3));  // [D, W_hr, H_hr, 1]
            tokens        = ggml_add(ctx->ggml_ctx, tokens, frame_emb);

            for (int64_t i = 0; i < cfg.depth; ++i) {
                auto blk = std::dynamic_pointer_cast<TransformerBlock>(blocks["blocks." + std::to_string(i)]);
                tokens   = blk->forward(ctx, tokens, cond, rel_idx_i32, (i % 2) == 1 ? shift_mask_f32 : nullptr);
            }

            auto out_mod_lin = std::dynamic_pointer_cast<Linear>(blocks["output_modulation.1"]);
            auto out_mod     = out_mod_lin->forward(ctx, ggml_silu(ctx->ggml_ctx, cond));  // [2*D]
            auto shift_o     = ggml_reshape_4d(ctx->ggml_ctx, ggml_cont(ctx->ggml_ctx, ggml_view_1d(ctx->ggml_ctx, out_mod, cfg.width, 0)), cfg.width, 1, 1, 1);
            auto scale_o     = ggml_reshape_4d(ctx->ggml_ctx, ggml_cont(ctx->ggml_ctx, ggml_view_1d(ctx->ggml_ctx, out_mod, cfg.width, static_cast<size_t>(cfg.width) * out_mod->nb[0])), cfg.width, 1, 1, 1);

            auto h       = ggml_ext_modulate(ctx, ggml_norm(ctx->ggml_ctx, tokens, 1e-6f), shift_o, scale_o);
            auto out_lin = std::dynamic_pointer_cast<Linear>(blocks["output"]);
            auto vel     = out_lin->forward(ctx, h);                                                      // [16, W_hr, H_hr, 1]
            vel          = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, vel, 2, 0, 1, 3));        // [W_hr, H_hr, 16, 1]
            return vel;
        }
    };

    inline sd::Tensor<float> replicate_pad_2d(const sd::Tensor<float>& src, int64_t pad_w, int64_t pad_h) {
        const int64_t W  = src.shape()[0];
        const int64_t H  = src.shape()[1];
        const int64_t C  = src.shape()[2];
        const int64_t Wp = W + pad_w;
        const int64_t Hp = H + pad_h;
        sd::Tensor<float> out({Wp, Hp, C, 1});
        const float* sp = src.data();
        float* dp       = out.data();
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t y = 0; y < Hp; ++y) {
                int64_t sy = std::min(y, H - 1);
                for (int64_t x = 0; x < Wp; ++x) {
                    int64_t sx               = std::min(x, W - 1);
                    dp[(c * Hp + y) * Wp + x] = sp[(c * H + sy) * W + sx];
                }
            }
        }
        return out;
    }

    inline sd::Tensor<float> bilinear_2x_align_false(const sd::Tensor<float>& src) {
        const int64_t W  = src.shape()[0];
        const int64_t H  = src.shape()[1];
        const int64_t C  = src.shape()[2];
        const int64_t W2 = W * 2;
        const int64_t H2 = H * 2;
        sd::Tensor<float> out({W2, H2, C, 1});
        const float* sp = src.data();
        float* dp       = out.data();
        for (int64_t c = 0; c < C; ++c) {
            const float* sc = sp + c * H * W;
            float* dc       = dp + c * H2 * W2;
            for (int64_t y = 0; y < H2; ++y) {
                float fy = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
                fy       = std::clamp(fy, 0.0f, static_cast<float>(H - 1));
                int64_t y0 = static_cast<int64_t>(std::floor(fy));
                int64_t y1 = std::min(y0 + 1, H - 1);
                float wy   = fy - static_cast<float>(y0);
                for (int64_t x = 0; x < W2; ++x) {
                    float fx = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                    fx       = std::clamp(fx, 0.0f, static_cast<float>(W - 1));
                    int64_t x0 = static_cast<int64_t>(std::floor(fx));
                    int64_t x1 = std::min(x0 + 1, W - 1);
                    float wx   = fx - static_cast<float>(x0);
                    float v00  = sc[y0 * W + x0];
                    float v01  = sc[y0 * W + x1];
                    float v10  = sc[y1 * W + x0];
                    float v11  = sc[y1 * W + x1];
                    float v0   = v00 + (v01 - v00) * wx;
                    float v1   = v10 + (v11 - v10) * wx;
                    dc[y * W2 + x] = v0 + (v1 - v0) * wy;
                }
            }
        }
        return out;
    }

    inline sd::Tensor<int32_t> build_relative_index() {
        const int wt = WINDOW_SIZE * WINDOW_SIZE;
        sd::Tensor<int32_t> idx({wt * wt});
        int32_t* p = idx.data();
        for (int q = 0; q < wt; ++q) {
            int qy = q / WINDOW_SIZE;
            int qx = q % WINDOW_SIZE;
            for (int k = 0; k < wt; ++k) {
                int ky         = k / WINDOW_SIZE;
                int kx         = k % WINDOW_SIZE;
                int dy         = qy - ky + WINDOW_SIZE - 1;
                int dx         = qx - kx + WINDOW_SIZE - 1;
                p[q * wt + k]  = dy * (2 * WINDOW_SIZE - 1) + dx;
            }
        }
        return idx;
    }

    inline sd::Tensor<float> build_shift_mask(int64_t W, int64_t H) {
        const int64_t shift = WINDOW_SIZE / 2;
        const int64_t nc    = W / WINDOW_SIZE;
        const int64_t nr    = H / WINDOW_SIZE;
        const int64_t nw    = nc * nr;
        const int64_t wt    = WINDOW_SIZE * WINDOW_SIZE;

        auto region_of = [](int64_t pos, int64_t size, int64_t sh) -> int {
            if (pos < size - WINDOW_SIZE) return 0;
            if (pos < size - sh) return 1;
            return 2;
        };

        sd::Tensor<float> mask({wt, wt, 1, nw});
        float* mp = mask.data();
        for (int64_t r = 0; r < nr; ++r) {
            for (int64_t c = 0; c < nc; ++c) {
                int64_t win_id = r * nc + c;
                int labels[64];
                for (int wy = 0; wy < WINDOW_SIZE; ++wy) {
                    int ry = region_of(r * WINDOW_SIZE + wy, H, shift);
                    for (int wx = 0; wx < WINDOW_SIZE; ++wx) {
                        int rx              = region_of(c * WINDOW_SIZE + wx, W, shift);
                        labels[wy * 8 + wx] = ry * 3 + rx;
                    }
                }
                float* wm = mp + win_id * wt * wt;
                for (int q = 0; q < wt; ++q) {
                    for (int k = 0; k < wt; ++k) {
                        wm[q * wt + k] = (labels[q] == labels[k]) ? 0.0f : -1e9f;
                    }
                }
            }
        }
        return mask;
    }

    struct SteppeLatentUpscalerRunner : public GGMLRunner {
        SteppeWanConfig config;
        std::unique_ptr<SteppeWanNet> model;
        std::string weight_prefix;

        SteppeLatentUpscalerRunner(ggml_backend_t backend,
                                   const String2TensorStorage& tensor_storage_map,
                                   const std::string& prefix                           = "",
                                   std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : GGMLRunner(backend, weight_manager),
              weight_prefix(prefix) {
            config = SteppeWanConfig::detect_from_weights(tensor_storage_map, prefix);
            if (!config.valid) {
                return;
            }
            if (!config.guided) {
                LOG_ERROR("steppe wan upscaler: only 1-step guided models are supported");
                return;
            }
            LOG_INFO("steppe wan upscaler: width=%" PRId64 " depth=%" PRId64 " head_dim=%" PRId64 " mlp=%" PRId64 " src_w=%" PRId64,
                     config.width, config.depth, config.head_dim, config.mlp_hidden, config.source_encoder_width);
            model = std::make_unique<SteppeWanNet>(config);
            model->init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "steppe_wan_latent_upscaler";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            if (model) {
                model->get_param_tensors(tensors, weight_prefix);
            }
        }

        sd::Tensor<float> compute(const int n_threads,
                                  const sd::Tensor<float>& latent,
                                  int64_t seed   = 42,
                                  float hff      = 0.9f,
                                  float guidance = 1.0f) {
            if (!model) {
                LOG_ERROR("steppe wan upscaler is not loaded");
                return {};
            }
            // Allow env overrides for quick benchmarking
            if (const char* env_hff = std::getenv("SD_STEPPE_HFF")) {
                hff = std::strtof(env_hff, nullptr);
            }
            if (const char* env_g = std::getenv("SD_STEPPE_GUIDANCE")) {
                guidance = std::strtof(env_g, nullptr);
            }
            if (const char* env_s = std::getenv("SD_STEPPE_SEED")) {
                seed = std::strtoll(env_s, nullptr, 10);
            }

            // Accept [W, H, 16, 1] or [W, H, 1, 16, 1]
            const bool is_5d = (latent.dim() == 5);
            int64_t W_lr     = latent.shape()[0];
            int64_t H_lr     = latent.shape()[1];
            int64_t C        = is_5d ? latent.shape()[3] : latent.shape()[2];
            if (C != LATENT_CHANNELS) {
                LOG_ERROR("steppe wan upscaler expects 16 channels, got %" PRId64, C);
                return {};
            }
            sd::Tensor<float> src_4d({W_lr, H_lr, C, 1});
            std::copy_n(latent.data(), W_lr * H_lr * C, src_4d.data());

            const int64_t mult  = WINDOW_SIZE / 2;  // 4
            const int64_t pad_w = (mult - (W_lr % mult)) % mult;
            const int64_t pad_h = (mult - (H_lr % mult)) % mult;
            sd::Tensor<float> src_pad = (pad_w || pad_h) ? replicate_pad_2d(src_4d, pad_w, pad_h) : src_4d;
            const int64_t W_hr_pad    = src_pad.shape()[0] * 2;
            const int64_t H_hr_pad    = src_pad.shape()[1] * 2;

            sd::Tensor<float> aligned = bilinear_2x_align_false(src_pad);

            // Generate unit Gaussian noise (or load from file for exact PyTorch parity testing)
            sd::Tensor<float> noise({W_hr_pad, H_hr_pad, C, 1});
            const char* noise_file = std::getenv("SD_STEPPE_NOISE_FILE");
            bool loaded_noise      = false;
            if (noise_file && *noise_file) {
                std::ifstream ifs(noise_file, std::ios::binary);
                if (ifs) {
                    ifs.read(reinterpret_cast<char*>(noise.data()), static_cast<std::streamsize>(noise.numel() * sizeof(float)));
                    if (ifs.gcount() == static_cast<std::streamsize>(noise.numel() * sizeof(float))) {
                        loaded_noise = true;
                        LOG_INFO("steppe wan upscaler: loaded noise from %s", noise_file);
                    }
                }
            }
            if (!loaded_noise) {
                std::mt19937_64 rng(static_cast<uint64_t>(seed));
                std::normal_distribution<float> dist(0.0f, NOISE_SCALE);
                float* np = noise.data();
                for (int64_t i = 0; i < noise.numel(); ++i) {
                    np[i] = dist(rng);
                }
            }

            // stacked = concat([noise, aligned], channel_dim=2) -> [W_hr_pad, H_hr_pad, 32, 1]
            sd::Tensor<float> stacked({W_hr_pad, H_hr_pad, 2 * C, 1});
            const int64_t plane = W_hr_pad * H_hr_pad * C;
            std::copy_n(noise.data(), plane, stacked.data());
            std::copy_n(aligned.data(), plane, stacked.data() + plane);

            const bool use_hff = (hff >= 0.0f);
            sd::Tensor<float> sigma_emb    = sd::Tensor<float>::from_vector(make_sinusoidal_embedding(STUDENT_SIGMA, SIGMA_SCALE));
            sd::Tensor<float> hff_emb      = sd::Tensor<float>::from_vector(make_sinusoidal_embedding(use_hff ? hff : 0.0f, HFF_SCALE));
            sd::Tensor<float> guidance_emb = sd::Tensor<float>::from_vector(make_sinusoidal_embedding(guidance - 1.0f, GUIDANCE_SCALE));
            sd::Tensor<float> frame_emb    = sd::Tensor<float>::from_vector(make_sinusoidal_embedding(0.0f, 1.0f));
            sd::Tensor<int32_t> rel_idx    = build_relative_index();
            sd::Tensor<float> shift_mask   = build_shift_mask(W_hr_pad, H_hr_pad);

            auto get_graph = [&]() -> ggml_cgraph* {
                ggml_cgraph* gf   = new_graph_custom(STEPPE_GRAPH_SIZE);
                auto runner_ctx   = get_context();
                ggml_tensor* t_sr = make_input(src_pad);
                ggml_tensor* t_st = make_input(stacked);
                ggml_tensor* t_se = make_input(sigma_emb);
                ggml_tensor* t_he = make_input(hff_emb);
                ggml_tensor* t_ge = make_input(guidance_emb);
                ggml_tensor* t_fe = make_input(frame_emb);
                ggml_tensor* t_ri = make_input(rel_idx);
                ggml_tensor* t_sm = make_input(shift_mask);
                ggml_tensor* vel  = model->forward(&runner_ctx, t_sr, t_st, t_se, t_he, use_hff, t_ge, t_fe, t_ri, t_sm);
                ggml_build_forward_expand(gf, vel);
                return gf;
            };

            auto vel_opt = GGMLRunner::compute(get_graph, n_threads, false);
            if (!vel_opt || vel_opt->empty()) {
                return {};
            }
            sd::Tensor<float> vel = std::move(*vel_opt);

            // residual = noise - vel; out = aligned + residual_std * residual; crop to [2*W_lr, 2*H_lr]
            const int64_t W_out = W_lr * 2;
            const int64_t H_out = H_lr * 2;
            sd::Tensor<float> out = is_5d ? sd::Tensor<float>({W_out, H_out, 1, C, 1})
                                          : sd::Tensor<float>({W_out, H_out, C, 1});
            const float* np = noise.data();
            const float* vp = vel.data();
            const float* ap = aligned.data();
            float* op       = out.data();
            for (int64_t c = 0; c < C; ++c) {
                float rstd = RESIDUAL_STD_SPATIAL[static_cast<size_t>(c)];
                for (int64_t y = 0; y < H_out; ++y) {
                    for (int64_t x = 0; x < W_out; ++x) {
                        int64_t si                = (c * H_hr_pad + y) * W_hr_pad + x;
                        int64_t di                = (c * H_out + y) * W_out + x;
                        op[di]                    = ap[si] + rstd * (np[si] - vp[si]);
                    }
                }
            }
            return out;
        }
    };

}  // namespace SteppeWanUpsampler

#endif  // __SD_MODEL_UPSCALER_STEPPE_LATENT_UPSCALER_HPP__
