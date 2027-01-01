#ifndef __SD_MODEL_DIFFUSION_ANIMA_HPP__
#define __SD_MODEL_DIFFUSION_ANIMA_HPP__

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include "core/pe_cache.h"
#include "model/diffusion/anima_lowmem.hpp"

#include "model/common/block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/flux.hpp"
#include "model/diffusion/model.hpp"
#include "model/diffusion/anima_snapref.hpp"  // SnapRef port (Apache-2.0, see LICENSE-SnapRef)

namespace Anima {
    constexpr int ANIMA_GRAPH_SIZE = 65536;

    struct AnimaConfig {
        int64_t in_channels       = 16;
        int64_t out_channels      = 16;
        int64_t hidden_size       = 2048;
        int64_t text_embed_dim    = 1024;
        int64_t num_heads         = 16;
        int64_t head_dim          = 128;
        int patch_size            = 2;
        int64_t num_layers        = 28;
        std::vector<int> axes_dim = {44, 42, 42};
        int theta                 = 10000;

        static AnimaConfig detect_from_weights(const String2TensorStorage& tensor_storage_map, const std::string& prefix) {
            AnimaConfig config;
            int64_t detected_layers = 0;
            std::string layer_tag   = prefix.empty() ? "blocks." : prefix + ".blocks.";
            for (const auto& [name, _] : tensor_storage_map) {
                size_t pos = name.find(layer_tag);
                if (pos == std::string::npos) {
                    continue;
                }
                size_t start = pos + layer_tag.size();
                size_t end   = name.find('.', start);
                if (end == std::string::npos) {
                    continue;
                }
                int64_t layer_id = atoll(name.substr(start, end - start).c_str());
                detected_layers  = std::max(detected_layers, layer_id + 1);
            }
            if (detected_layers > 0) {
                config.num_layers = detected_layers;
                LOG_VERBOSE("anima: num_layers = %" PRId64 ", hidden_size = %" PRId64 ", num_heads = %" PRId64 ", head_dim = %" PRId64,
                            config.num_layers,
                            config.hidden_size,
                            config.num_heads,
                            config.head_dim);
            }
            return config;
        }
    };

    __STATIC_INLINE__ ggml_tensor* apply_gate(ggml_context* ctx,
                                              ggml_tensor* x,
                                              ggml_tensor* gate) {
        gate = ggml_reshape_3d(ctx, gate, gate->ne[0], 1, gate->ne[1]);  // [N, 1, C]
        return ggml_mul(ctx, x, gate);
    }

    struct XEmbedder : public GGMLBlock {
    public:
        XEmbedder(int64_t in_dim, int64_t out_dim) {
            blocks["proj.1"] = std::make_shared<Linear>(in_dim, out_dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto proj = std::dynamic_pointer_cast<Linear>(blocks["proj.1"]);
            return proj->forward(ctx, x);
        }
    };

    struct TimestepEmbedder : public GGMLBlock {
    public:
        TimestepEmbedder(int64_t in_dim, int64_t out_dim) {
            blocks["1.linear_1"] = std::make_shared<Linear>(in_dim, in_dim, false);
            blocks["1.linear_2"] = std::make_shared<Linear>(in_dim, out_dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto linear_1 = std::dynamic_pointer_cast<Linear>(blocks["1.linear_1"]);
            auto linear_2 = std::dynamic_pointer_cast<Linear>(blocks["1.linear_2"]);

            x = linear_1->forward(ctx, x);
            x = ggml_silu_inplace(ctx->ggml_ctx, x);
            x = linear_2->forward(ctx, x);
            return x;
        }
    };

    struct AdaLayerNormZero : public GGMLBlock {
    protected:
        int64_t in_features;

    public:
        AdaLayerNormZero(int64_t in_features, int64_t hidden_features = 256)
            : in_features(in_features) {
            blocks["norm"] = std::make_shared<LayerNorm>(in_features, 1e-6f, false, false);
            blocks["1"]    = std::make_shared<Linear>(in_features, hidden_features, false);
            blocks["2"]    = std::make_shared<Linear>(hidden_features, 3 * in_features, false);
        }

        ggml_tensor* modulation(GGMLRunnerContext* ctx, ggml_tensor* embedded_timestep, ggml_tensor* temb) {
            auto linear_1 = std::dynamic_pointer_cast<Linear>(blocks["1"]);
            auto linear_2 = std::dynamic_pointer_cast<Linear>(blocks["2"]);

            auto emb = ggml_silu(ctx->ggml_ctx, embedded_timestep);
            emb      = linear_1->forward(ctx, emb);
            emb      = linear_2->forward(ctx, emb);  // [N, 3*C]

            if (temb != nullptr) {
                emb = ggml_add(ctx->ggml_ctx, emb, temb);
            }
            return emb;
        }

        // mod: a modulation computed beforehand (see anima_lowmem.hpp); the adaLN weights are then not touched
        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                                      ggml_tensor* hidden_states,
                                                      ggml_tensor* embedded_timestep,
                                                      ggml_tensor* temb = nullptr,
                                                      ggml_tensor* mod  = nullptr) {
            auto norm = std::dynamic_pointer_cast<LayerNorm>(blocks["norm"]);
            auto emb  = mod != nullptr ? mod : modulation(ctx, embedded_timestep, temb);

            auto emb_chunks = ggml_ext_chunk(ctx, emb, 3, 0);
            auto shift      = emb_chunks[0];
            auto scale      = emb_chunks[1];
            auto gate       = emb_chunks[2];

            auto x = norm->forward(ctx, hidden_states);
            x      = Flux::modulate(ctx, x, shift, scale);

            return {x, gate};
        }
    };

    struct AdaLayerNorm : public GGMLBlock {
    protected:
        int64_t embedding_dim;

    public:
        AdaLayerNorm(int64_t in_features, int64_t hidden_features = 256)
            : embedding_dim(in_features) {
            blocks["norm"] = std::make_shared<LayerNorm>(in_features, 1e-6f, false, false);
            blocks["1"]    = std::make_shared<Linear>(in_features, hidden_features, false);
            blocks["2"]    = std::make_shared<Linear>(hidden_features, 2 * in_features, false);
        }

        ggml_tensor* modulation(GGMLRunnerContext* ctx, ggml_tensor* embedded_timestep, ggml_tensor* temb) {
            auto linear_1 = std::dynamic_pointer_cast<Linear>(blocks["1"]);
            auto linear_2 = std::dynamic_pointer_cast<Linear>(blocks["2"]);

            auto emb = ggml_silu(ctx->ggml_ctx, embedded_timestep);
            emb      = linear_1->forward(ctx, emb);
            emb      = linear_2->forward(ctx, emb);  // [N, 2*C]

            if (temb != nullptr) {
                auto temb_2c = ggml_view_2d(ctx->ggml_ctx, temb, 2 * embedding_dim, temb->ne[1], temb->nb[1], 0);
                emb          = ggml_add(ctx->ggml_ctx, emb, temb_2c);
            }
            return emb;
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* hidden_states,
                             ggml_tensor* embedded_timestep,
                             ggml_tensor* temb = nullptr,
                             ggml_tensor* mod  = nullptr) {
            auto norm = std::dynamic_pointer_cast<LayerNorm>(blocks["norm"]);
            auto emb  = mod != nullptr ? mod : modulation(ctx, embedded_timestep, temb);

            auto emb_chunks = ggml_ext_chunk(ctx, emb, 2, 0);
            auto shift      = emb_chunks[0];
            auto scale      = emb_chunks[1];

            auto x = norm->forward(ctx, hidden_states);
            x      = Flux::modulate(ctx, x, shift, scale);
            return x;
        }
    };

    struct AnimaAttention : public GGMLBlock {
    protected:
        int64_t num_heads;
        int64_t head_dim;
        std::string out_proj_name;

    public:
        AnimaAttention(int64_t query_dim,
                       int64_t context_dim,
                       int64_t num_heads,
                       int64_t head_dim,
                       const std::string& out_proj_name = "output_proj")
            : num_heads(num_heads), head_dim(head_dim), out_proj_name(out_proj_name) {
            int64_t inner_dim = num_heads * head_dim;

            blocks["q_proj"]            = std::make_shared<Linear>(query_dim, inner_dim, false);
            blocks["k_proj"]            = std::make_shared<Linear>(context_dim, inner_dim, false);
            blocks["v_proj"]            = std::make_shared<Linear>(context_dim, inner_dim, false);
            blocks["q_norm"]            = std::make_shared<RMSNorm>(head_dim, 1e-6f);
            blocks["k_norm"]            = std::make_shared<RMSNorm>(head_dim, 1e-6f);
            blocks[this->out_proj_name] = std::make_shared<Linear>(inner_dim, query_dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* hidden_states,
                             ggml_tensor* encoder_hidden_states = nullptr,
                             ggml_tensor* pe_q                  = nullptr,
                             ggml_tensor* pe_k                  = nullptr,
                             const SnapRefBlockState* snapref   = nullptr,
                             bool cross                         = false,
                             ggml_tensor* sinks                 = nullptr) {
            if (encoder_hidden_states == nullptr) {
                encoder_hidden_states = hidden_states;
            }

            auto q_proj   = std::dynamic_pointer_cast<Linear>(blocks["q_proj"]);
            auto k_proj   = std::dynamic_pointer_cast<Linear>(blocks["k_proj"]);
            auto v_proj   = std::dynamic_pointer_cast<Linear>(blocks["v_proj"]);
            auto q_norm   = std::dynamic_pointer_cast<RMSNorm>(blocks["q_norm"]);
            auto k_norm   = std::dynamic_pointer_cast<RMSNorm>(blocks["k_norm"]);
            auto out_proj = std::dynamic_pointer_cast<Linear>(blocks[out_proj_name]);

            auto q = q_proj->forward(ctx, hidden_states);
            auto k = k_proj->forward(ctx, encoder_hidden_states);
            auto v = v_proj->forward(ctx, encoder_hidden_states);
            const SnapRefBlockLora* lora = snapref ? snapref->lora : nullptr;
            if (lora) {
                q = snapref_lora(ctx->ggml_ctx, cross ? &lora->cross_q : &lora->self_q, hidden_states, q);
                if (!cross) {
                    k = snapref_lora(ctx->ggml_ctx, &lora->self_k, encoder_hidden_states, k);
                    v = snapref_lora(ctx->ggml_ctx, &lora->self_v, encoder_hidden_states, v);
                }
            }

            int64_t N   = q->ne[2];
            int64_t L_q = q->ne[1];
            int64_t L_k = k->ne[1];

            auto q4 = ggml_reshape_4d(ctx->ggml_ctx, q, head_dim, num_heads, L_q, N);  // [N, L_q, H, D]
            auto k4 = ggml_reshape_4d(ctx->ggml_ctx, k, head_dim, num_heads, L_k, N);  // [N, L_k, H, D]
            auto v4 = ggml_reshape_4d(ctx->ggml_ctx, v, head_dim, num_heads, L_k, N);  // [N, L_k, H, D]

            q4 = q_norm->forward(ctx, q4);
            k4 = k_norm->forward(ctx, k4);

            ggml_tensor* attn_out = nullptr;
            if (pe_q != nullptr || pe_k != nullptr) {
                if (pe_q == nullptr) {
                    pe_q = pe_k;
                }
                if (pe_k == nullptr) {
                    pe_k = pe_q;
                }
                auto q_rope              = Rope::apply_rope(ctx, q4, pe_q, false);
                auto k_rope              = Rope::apply_rope(ctx, k4, pe_k, false);
                ggml_tensor* attn_k      = k_rope;
                ggml_tensor* attn_v      = v4;
                ggml_tensor* attn_mask   = nullptr;
                const SnapRefAttention* sr = (snapref && !cross) ? snapref->attn : nullptr;
                if (sr && sr->mode == SnapRefAttention::Mode::RECORD) {
                    // Self-attention K (after norm and RoPE) and V of the reference tokens, kept for sampling.
                    GGML_ASSERT(N == 1);
                    const std::string base = sr->name + "." + std::to_string(snapref->block);
                    auto keep              = [&](ggml_tensor* t, const char* part) {
                        auto flat = ggml_reshape_2d(ctx->ggml_ctx, ggml_cont(ctx->ggml_ctx, t), num_heads * head_dim, L_k);
                        const std::string key = base + "." + part;
                        if (sr->record_files && sr->record_keys && ctx->graph != nullptr) {
                            auto pos = sr->record_files->find(key);
                            if (pos != sr->record_files->end() && pos->second->type == sr->type &&
                                pos->second->ne[0] == flat->ne[0] && pos->second->ne[1] == flat->ne[1] &&
                                ggml_is_contiguous(pos->second)) {
                                // ggml_cpy performs the same F32->F16 conversion as
                                // ggml_cast but uses preallocated file-backed output.
                                auto copy = ggml_cpy(ctx->ggml_ctx, flat, pos->second);
                                ggml_set_output(copy);
                                ctx->expand_graph(copy);
                                sr->record_keys->insert(key);
                                return;
                            }
                        }
                        auto copy = ggml_cast(ctx->ggml_ctx, flat, sr->type);
                        ctx->persist_cache_tensor(key, copy);
                    };
                    keep(k4, "k");  // before RoPE, so that it does not depend on the size of the image
                    keep(v4, "v");
                } else if (sr && sr->mode == SnapRefAttention::Mode::ATTEND) {
                    GGML_ASSERT(N == 1);
                    std::vector<ggml_tensor*> ks, vs;
                    for (size_t r = 0; r < sr->ref_lengths.size(); ++r) {
                        const std::string base = sr->ref_names[r] + "." + std::to_string(snapref->block);
                        auto find              = [&](const std::string& n) {
                            if (sr->files) {
                                auto it = sr->files->find(n);
                                if (it != sr->files->end()) return it->second;
                            }
                            return ctx->load_cache_tensor(n);
                        };
                        auto rk = find(base + ".k");
                        auto rv = find(base + ".v");
                        GGML_ASSERT(rk != nullptr && rv != nullptr);
                        const int64_t len = sr->ref_lengths[r];
                        if (rk->type != GGML_TYPE_F32) rk = ggml_cast(ctx->ggml_ctx, rk, GGML_TYPE_F32);
                        if (rv->type != GGML_TYPE_F32) rv = ggml_cast(ctx->ggml_ctx, rv, GGML_TYPE_F32);
                        rk = ggml_reshape_4d(ctx->ggml_ctx, rk, head_dim, num_heads, len, 1);
                        ks.push_back(Rope::apply_rope(ctx, rk, sr->ref_pe[r], false));
                        vs.push_back(ggml_reshape_4d(ctx->ggml_ctx, rv, head_dim, num_heads, len, 1));
                    }
                    for (size_t r = ks.size(); r-- > 0;) {
                        attn_k = ggml_concat(ctx->ggml_ctx, ks[r], attn_k, 1);
                        attn_v = ggml_concat(ctx->ggml_ctx, vs[r], attn_v, 2);
                    }
                    attn_mask = sr->mask;
                }
                attn_out = ggml_ext_attention_ext(ctx,
                                                  q_rope,
                                                  attn_k,
                                                  attn_v,
                                                  num_heads,
                                                  attn_mask,
                                                  true,
                                                  ctx->attn_type);
            } else {
                auto q_flat = ggml_reshape_3d(ctx->ggml_ctx, q4, head_dim * num_heads, L_q, N);
                auto k_flat = ggml_reshape_3d(ctx->ggml_ctx, k4, head_dim * num_heads, L_k, N);
                attn_out    = ggml_ext_attention_ext(ctx,
                                                     q_flat,
                                                     k_flat,
                                                     v,
                                                     num_heads,
                                                     nullptr,
                                                     false,
                                                     ctx->attn_type,
                                                     1.0f,
                                                     nullptr,
                                                     -1,
                                                     sinks);
            }

            auto out = out_proj->forward(ctx, attn_out);
            if (lora) {
                out = snapref_lora(ctx->ggml_ctx, cross ? &lora->cross_o : &lora->self_o, attn_out, out);
            }
            return out;
        }
    };

    struct AnimaMLP : public GGMLBlock {
    public:
        AnimaMLP(int64_t dim, int64_t hidden_dim) {
            blocks["layer1"] = std::make_shared<Linear>(dim, hidden_dim, false);
            blocks["layer2"] = std::make_shared<Linear>(hidden_dim, dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, const SnapRefBlockLora* lora = nullptr) {
            auto layer1 = std::dynamic_pointer_cast<Linear>(blocks["layer1"]);
            auto layer2 = std::dynamic_pointer_cast<Linear>(blocks["layer2"]);

            auto h = layer1->forward(ctx, x);
            if (lora) h = snapref_lora(ctx->ggml_ctx, &lora->mlp1, x, h);
            h      = ggml_ext_gelu(ctx, h, true);
            auto y = layer2->forward(ctx, h);
            if (lora) y = snapref_lora(ctx->ggml_ctx, &lora->mlp2, h, y);
            return y;
        }
    };

    struct AdapterMLP : public GGMLBlock {
    public:
        AdapterMLP(int64_t dim, int64_t hidden_dim) {
            blocks["0"] = std::make_shared<Linear>(dim, hidden_dim, true);
            blocks["2"] = std::make_shared<Linear>(hidden_dim, dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto layer0 = std::dynamic_pointer_cast<Linear>(blocks["0"]);
            auto layer2 = std::dynamic_pointer_cast<Linear>(blocks["2"]);

            x = layer0->forward(ctx, x);
            x = ggml_ext_gelu(ctx, x, true);
            x = layer2->forward(ctx, x);
            return x;
        }
    };

    struct LLMAdapterBlock : public GGMLBlock {
    public:
        LLMAdapterBlock(int64_t model_dim = 1024, int64_t source_dim = 1024, int64_t num_heads = 16, int64_t head_dim = 64) {
            blocks["norm_self_attn"]  = std::make_shared<RMSNorm>(model_dim, 1e-6f);
            blocks["self_attn"]       = std::make_shared<AnimaAttention>(model_dim, model_dim, num_heads, head_dim, "o_proj");
            blocks["norm_cross_attn"] = std::make_shared<RMSNorm>(model_dim, 1e-6f);
            blocks["cross_attn"]      = std::make_shared<AnimaAttention>(model_dim, source_dim, num_heads, head_dim, "o_proj");
            blocks["norm_mlp"]        = std::make_shared<RMSNorm>(model_dim, 1e-6f);
            blocks["mlp"]             = std::make_shared<AdapterMLP>(model_dim, model_dim * 4);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* context,
                             ggml_tensor* target_pe,
                             ggml_tensor* context_pe) {
            auto norm_self_attn  = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_self_attn"]);
            auto self_attn       = std::dynamic_pointer_cast<AnimaAttention>(blocks["self_attn"]);
            auto norm_cross_attn = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_cross_attn"]);
            auto cross_attn      = std::dynamic_pointer_cast<AnimaAttention>(blocks["cross_attn"]);
            auto norm_mlp        = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_mlp"]);
            auto mlp             = std::dynamic_pointer_cast<AdapterMLP>(blocks["mlp"]);

            auto h = norm_self_attn->forward(ctx, x);
            h      = self_attn->forward(ctx, h, nullptr, target_pe, target_pe);
            x      = ggml_add(ctx->ggml_ctx, x, h);

            h = norm_cross_attn->forward(ctx, x);
            h = cross_attn->forward(ctx, h, context, target_pe, context_pe);
            x = ggml_add(ctx->ggml_ctx, x, h);

            h = norm_mlp->forward(ctx, x);
            h = mlp->forward(ctx, h);
            x = ggml_add(ctx->ggml_ctx, x, h);

            return x;
        }
    };

    struct LLMAdapter : public GGMLBlock {
    protected:
        int num_layers;

    public:
        LLMAdapter(int64_t source_dim = 1024,
                   int64_t target_dim = 1024,
                   int64_t model_dim  = 1024,
                   int num_layers     = 6,
                   int num_heads      = 16)
            : num_layers(num_layers) {
            int64_t head_dim = model_dim / num_heads;

            blocks["embed"] = std::make_shared<Embedding>(32128, target_dim);
            for (int i = 0; i < num_layers; i++) {
                blocks["blocks." + std::to_string(i)] =
                    std::make_shared<LLMAdapterBlock>(model_dim, source_dim, num_heads, head_dim);
            }
            blocks["out_proj"] = std::make_shared<Linear>(model_dim, target_dim, true);
            blocks["norm"]     = std::make_shared<RMSNorm>(target_dim, 1e-6f);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* source_hidden_states,
                             ggml_tensor* target_input_ids,
                             ggml_tensor* target_pe,
                             ggml_tensor* source_pe) {
            GGML_ASSERT(target_input_ids != nullptr);
            if (ggml_n_dims(target_input_ids) == 1) {
                target_input_ids = ggml_reshape_2d(ctx->ggml_ctx, target_input_ids, target_input_ids->ne[0], 1);
            }

            auto embed    = std::dynamic_pointer_cast<Embedding>(blocks["embed"]);
            auto out_proj = std::dynamic_pointer_cast<Linear>(blocks["out_proj"]);
            auto norm     = std::dynamic_pointer_cast<RMSNorm>(blocks["norm"]);

            auto x = embed->forward(ctx, target_input_ids);  // [N, target_len, target_dim]

            for (int i = 0; i < num_layers; i++) {
                auto block = std::dynamic_pointer_cast<LLMAdapterBlock>(blocks["blocks." + std::to_string(i)]);
                x          = block->forward(ctx, x, source_hidden_states, target_pe, source_pe);
            }

            x = out_proj->forward(ctx, x);
            x = norm->forward(ctx, x);
            return x;
        }
    };

    struct TransformerBlock : public GGMLBlock {
    public:
        TransformerBlock(int64_t hidden_size,
                         int64_t text_embed_dim,
                         int64_t num_heads,
                         int64_t head_dim,
                         int64_t mlp_ratio      = 4,
                         int64_t adaln_lora_dim = 256) {
            blocks["adaln_modulation_self_attn"]  = std::make_shared<AdaLayerNormZero>(hidden_size, adaln_lora_dim);
            blocks["self_attn"]                   = std::make_shared<AnimaAttention>(hidden_size, hidden_size, num_heads, head_dim);
            blocks["adaln_modulation_cross_attn"] = std::make_shared<AdaLayerNormZero>(hidden_size, adaln_lora_dim);
            blocks["cross_attn"]                  = std::make_shared<AnimaAttention>(hidden_size, text_embed_dim, num_heads, head_dim);
            blocks["adaln_modulation_mlp"]        = std::make_shared<AdaLayerNormZero>(hidden_size, adaln_lora_dim);
            blocks["mlp"]                         = std::make_shared<AnimaMLP>(hidden_size, hidden_size * mlp_ratio);
        }

        void modulations(GGMLRunnerContext* ctx, ggml_tensor* embedded_timestep, ggml_tensor* temb, std::vector<ggml_tensor*>& out) {
            for (const char* name : {"adaln_modulation_self_attn", "adaln_modulation_cross_attn", "adaln_modulation_mlp"}) {
                out.push_back(std::dynamic_pointer_cast<AdaLayerNormZero>(blocks[name])->modulation(ctx, embedded_timestep, temb));
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* hidden_states,
                             ggml_tensor* encoder_hidden_states,
                             ggml_tensor* embedded_timestep,
                             ggml_tensor* temb,
                             ggml_tensor* image_pe,
                             const SnapRefBlockState* snapref = nullptr, ggml_tensor** mods = nullptr,
                             ggml_tensor* text_sinks = nullptr) {
            auto norm1 = std::dynamic_pointer_cast<AdaLayerNormZero>(blocks["adaln_modulation_self_attn"]);
            auto attn1 = std::dynamic_pointer_cast<AnimaAttention>(blocks["self_attn"]);
            auto norm2 = std::dynamic_pointer_cast<AdaLayerNormZero>(blocks["adaln_modulation_cross_attn"]);
            auto attn2 = std::dynamic_pointer_cast<AnimaAttention>(blocks["cross_attn"]);
            auto norm3 = std::dynamic_pointer_cast<AdaLayerNormZero>(blocks["adaln_modulation_mlp"]);
            auto mlp   = std::dynamic_pointer_cast<AnimaMLP>(blocks["mlp"]);

            auto [normed1, gate1] = norm1->forward(ctx, hidden_states, embedded_timestep, temb, mods ? mods[0] : nullptr);
            auto h                = attn1->forward(ctx, normed1, nullptr, image_pe, image_pe, snapref, false);
            if (snapref && snapref->last && snapref->attn && snapref->attn->mode == SnapRefAttention::Mode::RECORD) {
                return hidden_states;  // the K/V of the last block are kept: nothing after them is needed
            }
            hidden_states         = ggml_add(ctx->ggml_ctx, hidden_states, apply_gate(ctx->ggml_ctx, h, gate1));

            auto [normed2, gate2] = norm2->forward(ctx, hidden_states, embedded_timestep, temb, mods ? mods[1] : nullptr);
            h                     = attn2->forward(ctx, normed2, encoder_hidden_states, nullptr, nullptr, snapref, true, text_sinks);
            hidden_states         = ggml_add(ctx->ggml_ctx, hidden_states, apply_gate(ctx->ggml_ctx, h, gate2));

            auto [normed3, gate3] = norm3->forward(ctx, hidden_states, embedded_timestep, temb, mods ? mods[2] : nullptr);
            h                     = mlp->forward(ctx, normed3, snapref ? snapref->lora : nullptr);
            hidden_states         = ggml_add(ctx->ggml_ctx, hidden_states, apply_gate(ctx->ggml_ctx, h, gate3));

            return hidden_states;
        }
    };

    struct FinalLayer : public GGMLBlock {
    protected:
        int64_t hidden_size;
        int64_t patch_size;
        int64_t out_channels;

    public:
        FinalLayer(int64_t hidden_size, int64_t patch_size, int64_t out_channels)
            : hidden_size(hidden_size), patch_size(patch_size), out_channels(out_channels) {
            blocks["adaln_modulation"] = std::make_shared<AdaLayerNorm>(hidden_size, 256);
            blocks["linear"]           = std::make_shared<Linear>(hidden_size, patch_size * patch_size * out_channels, false);
        }

        ggml_tensor* modulation(GGMLRunnerContext* ctx, ggml_tensor* embedded_timestep, ggml_tensor* temb) {
            return std::dynamic_pointer_cast<AdaLayerNorm>(blocks["adaln_modulation"])->modulation(ctx, embedded_timestep, temb);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* hidden_states,
                             ggml_tensor* embedded_timestep,
                             ggml_tensor* temb,
                             ggml_tensor* mod = nullptr) {
            auto adaln  = std::dynamic_pointer_cast<AdaLayerNorm>(blocks["adaln_modulation"]);
            auto linear = std::dynamic_pointer_cast<Linear>(blocks["linear"]);

            hidden_states = adaln->forward(ctx, hidden_states, embedded_timestep, temb, mod);
            hidden_states = linear->forward(ctx, hidden_states);
            return hidden_states;
        }
    };

    struct AnimaNet : public GGMLBlock {
    public:
        AnimaConfig config;

    public:
        AnimaNet() = default;
        explicit AnimaNet(AnimaConfig config)
            : config(config) {
            blocks["x_embedder"]       = std::make_shared<XEmbedder>((config.in_channels + 1) * config.patch_size * config.patch_size, config.hidden_size);
            blocks["t_embedder"]       = std::make_shared<TimestepEmbedder>(config.hidden_size, config.hidden_size * 3);
            blocks["t_embedding_norm"] = std::make_shared<RMSNorm>(config.hidden_size, 1e-6f);
            for (int i = 0; i < config.num_layers; i++) {
                blocks["blocks." + std::to_string(i)] = std::make_shared<TransformerBlock>(config.hidden_size,
                                                                                           config.text_embed_dim,
                                                                                           config.num_heads,
                                                                                           config.head_dim);
            }
            blocks["final_layer"] = std::make_shared<FinalLayer>(config.hidden_size, config.patch_size, config.out_channels);
            blocks["llm_adapter"] = std::make_shared<LLMAdapter>(1024, 1024, 1024, 6, 16);
        }

        ggml_tensor* adapt_context(GGMLRunnerContext* ctx,
                                   ggml_tensor* encoder_hidden_states,
                                   ggml_tensor* t5_ids,
                                   ggml_tensor* t5_weights,
                                   ggml_tensor* adapter_q_pe,
                                   ggml_tensor* adapter_k_pe) {
            auto llm_adapter = std::dynamic_pointer_cast<LLMAdapter>(blocks["llm_adapter"]);
            auto adapted_context = llm_adapter->forward(ctx, encoder_hidden_states, t5_ids, adapter_q_pe, adapter_k_pe);
            if (t5_weights != nullptr) {
                auto w = t5_weights;
                if (ggml_n_dims(w) == 1) {
                    w = ggml_reshape_3d(ctx->ggml_ctx, w, 1, w->ne[0], 1);
                }
                w               = ggml_repeat_4d(ctx->ggml_ctx, w, adapted_context->ne[0], adapted_context->ne[1], adapted_context->ne[2], 1);
                adapted_context = ggml_mul(ctx->ggml_ctx, adapted_context, w);
            }
            if (adapted_context->ne[1] < 512) {
                auto pad_ctx    = ggml_ext_zeros(ctx,
                                                 adapted_context->ne[0],
                                                 512 - adapted_context->ne[1],
                                                 adapted_context->ne[2],
                                                 1);
                adapted_context = ggml_concat(ctx->ggml_ctx, adapted_context, pad_ctx, 1);
            } else if (adapted_context->ne[1] > 512) {
                adapted_context = ggml_ext_slice(ctx, adapted_context, 1, 0, 512);
            }
            return adapted_context;
        }

        // every adaLN modulation of one step: [3*C, num_layers*3 + 1]; the last row is the final layer's (2*C, zero-padded)
        ggml_tensor* modulation_table(GGMLRunnerContext* ctx, ggml_tensor* timestep) {
            auto t_embedder        = std::dynamic_pointer_cast<TimestepEmbedder>(blocks["t_embedder"]);
            auto t_embedding_norm  = std::dynamic_pointer_cast<RMSNorm>(blocks["t_embedding_norm"]);
            auto final_layer       = std::dynamic_pointer_cast<FinalLayer>(blocks["final_layer"]);
            auto timestep_proj     = ggml_ext_timestep_embedding(ctx, timestep, static_cast<int>(config.hidden_size));
            auto temb              = t_embedder->forward(ctx, timestep_proj);
            auto embedded_timestep = t_embedding_norm->forward(ctx, timestep_proj);
            std::vector<ggml_tensor*> rows;
            for (int i = 0; i < config.num_layers; i++) {
                std::dynamic_pointer_cast<TransformerBlock>(blocks["blocks." + std::to_string(i)])->modulations(ctx, embedded_timestep, temb, rows);
            }
            auto last = final_layer->modulation(ctx, embedded_timestep, temb);
            rows.push_back(ggml_concat(ctx->ggml_ctx, last, ggml_ext_zeros(ctx, config.hidden_size, 1, 1, 1), 0));
            ggml_tensor* table = rows[0];
            for (size_t i = 1; i < rows.size(); i++) {
                table = ggml_concat(ctx->ggml_ctx, table, rows[i], 1);
            }
            return table;
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* timestep,
                             ggml_tensor* encoder_hidden_states,
                             ggml_tensor* image_pe,
                             ggml_tensor* t5_ids                   = nullptr,
                             ggml_tensor* t5_weights               = nullptr,
                             ggml_tensor* adapter_q_pe             = nullptr,
                             ggml_tensor* adapter_k_pe             = nullptr,
                             std::vector<ggml_tensor*> ref_latents = {},
                             const std::vector<SnapRefBlockLora>* snapref_lora = nullptr,
                             const SnapRefAttention* snapref_attn            = nullptr,
                             ggml_tensor* snapref_mode_embed                 = nullptr,
                             ggml_tensor* mod_table                          = nullptr,
                             LowMemStream* stream                            = nullptr,
                             ggml_tensor* text_sinks                         = nullptr) {
            GGML_ASSERT(x->ne[3] == 1);

            auto x_embedder       = std::dynamic_pointer_cast<XEmbedder>(blocks["x_embedder"]);
            auto t_embedder       = std::dynamic_pointer_cast<TimestepEmbedder>(blocks["t_embedder"]);
            auto t_embedding_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["t_embedding_norm"]);
            auto final_layer      = std::dynamic_pointer_cast<FinalLayer>(blocks["final_layer"]);

            int64_t W = x->ne[0];
            int64_t H = x->ne[1];

            auto padding_mask = ggml_ext_zeros(ctx, x->ne[0], x->ne[1], 1, x->ne[3]);
            x                 = ggml_concat(ctx->ggml_ctx, x, padding_mask, 2);  // [N, C + 1, H, W]

            x               = DiT::pad_and_patchify(ctx, x, config.patch_size, config.patch_size);  // [N, h*w, (C+1)*ph*pw]
            int64_t img_len = x->ne[1];
            if (ref_latents.size() > 0) {
                for (ggml_tensor* ref : ref_latents) {
                    auto padding_mask = ggml_ext_zeros(ctx, ref->ne[0], ref->ne[1], 1, ref->ne[3]);
                    ref               = ggml_concat(ctx->ggml_ctx, ref, padding_mask, 2);  // [N, C + 1, H, W]
                    ref               = DiT::pad_and_patchify(ctx, ref, config.patch_size, config.patch_size);
                    x                 = ggml_concat(ctx->ggml_ctx, x, ref, 1);
                }
            }
            x = x_embedder->forward(ctx, x);

            auto timestep_proj     = ggml_ext_timestep_embedding(ctx, timestep, static_cast<int>(config.hidden_size));
            auto temb              = mod_table != nullptr ? nullptr : t_embedder->forward(ctx, timestep_proj);
            auto embedded_timestep = mod_table != nullptr ? nullptr : t_embedding_norm->forward(ctx, timestep_proj);
            if (snapref_mode_embed != nullptr) {
                // SnapRef reference pass: the mode embedding is added to the (normed) timestep embedding only
                embedded_timestep = ggml_add(ctx->ggml_ctx, embedded_timestep, snapref_mode_embed);
            }

            if (t5_ids != nullptr) {
                encoder_hidden_states = adapt_context(ctx, encoder_hidden_states, t5_ids, t5_weights, adapter_q_pe, adapter_k_pe);
            }

            sd::ggml_graph_cut::mark_graph_cut(x, "anima.prelude", "x");
            if (mod_table == nullptr) sd::ggml_graph_cut::mark_graph_cut(embedded_timestep, "anima.prelude", "embedded_timestep");
            if (mod_table == nullptr) sd::ggml_graph_cut::mark_graph_cut(temb, "anima.prelude", "temb");
            sd::ggml_graph_cut::mark_graph_cut(encoder_hidden_states, "anima.prelude", "context");

            for (int i = 0; i < config.num_layers; i++) {
                auto block = std::dynamic_pointer_cast<TransformerBlock>(blocks["blocks." + std::to_string(i)]);
                SnapRefBlockState snapref_state;
                const SnapRefBlockState* snapref = nullptr;
                if ((snapref_lora != nullptr && i < (int)snapref_lora->size()) || snapref_attn != nullptr) {
                    snapref_state.lora  = (snapref_lora != nullptr && i < (int)snapref_lora->size()) ? &(*snapref_lora)[i] : nullptr;
                    snapref_state.attn  = snapref_attn;
                    snapref_state.block = i;
                    snapref_state.last  = i + 1 == config.num_layers;
                    snapref             = &snapref_state;
                }
                ggml_tensor* mods[3] = {nullptr, nullptr, nullptr};
                if (mod_table != nullptr) {
                    for (int m = 0; m < 3; m++) {
                        mods[m] = ggml_view_2d(ctx->ggml_ctx, mod_table, mod_table->ne[0], 1, mod_table->nb[1], (i * 3 + m) * mod_table->nb[1]);
                    }
                }
                x = block->forward(ctx, x, encoder_hidden_states, embedded_timestep, temb, image_pe, snapref, mod_table != nullptr ? mods : nullptr, text_sinks);
                if (stream != nullptr && stream->active()) {
                    x = ggml_map_custom1_inplace(ctx->ggml_ctx, x, LowMemStream::after_block, 1, stream->tag(i));
                }
                sd::ggml_graph_cut::mark_graph_cut(x, "anima.blocks." + std::to_string(i), "x");
            }
            if (snapref_attn != nullptr && snapref_attn->mode == SnapRefAttention::Mode::RECORD) return ggml_cont(ctx->ggml_ctx, x);  // the last node is read back
            x = ggml_ext_slice(ctx, x, 1, 0, img_len);

            ggml_tensor* final_mod = nullptr;
            if (mod_table != nullptr) {
                final_mod = ggml_view_2d(ctx->ggml_ctx, mod_table, 2 * config.hidden_size, 1, mod_table->nb[1], config.num_layers * 3 * mod_table->nb[1]);
            }
            x = final_layer->forward(ctx, x, embedded_timestep, temb, final_mod);  // [N, h*w, ph*pw*C]

            x = DiT::unpatchify_and_crop(ctx, x, H, W, config.patch_size, config.patch_size, false);  // [N, C, H, W]

            return x;
        }
    };

    struct AnimaRunner : public DiffusionModelRunner {
        sd::PECache pe_cache_;

        // SnapRef state (see anima_snapref.hpp)
        struct SnapRefRun {
            const std::vector<SnapRefBlockLora>* lora = nullptr;
            SnapRefAttention attn;
            bool use_attn                     = false;
            ggml_tensor* mode_embed           = nullptr;
            const sd::Tensor<float>* image_pe = nullptr;  // RECORD: the reference's own RoPE
            const sd::Tensor<float>* mask     = nullptr;  // ATTEND: key bias
            std::vector<const sd::Tensor<float>*> ref_pe;  // ATTEND: RoPE of every reference
        };
        LowMemState lowmem_;  // see anima_lowmem.hpp
        std::unique_ptr<SnapRefAdapter> snapref_adapter_;
        SnapRefStreamWeights snapref_tgt_;
        ggml_type snapref_tgt_type_ = GGML_TYPE_COUNT;
        std::map<std::string, std::unique_ptr<SnapRefFile>> snapref_files_;  // by reference name
        std::map<std::string, ggml_tensor*> snapref_file_kv_;

    public:
        AnimaConfig config;
        AnimaNet net;

        AnimaRunner(ggml_backend_t backend,
                    const String2TensorStorage& tensor_storage_map      = {},
                    const std::string prefix                            = "model.diffusion_model",
                    std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(AnimaConfig::detect_from_weights(tensor_storage_map, prefix + ".net")) {
            net = AnimaNet(config);
            net.init(params_ctx, tensor_storage_map, prefix + ".net");
        }

        std::string get_desc() override {
            return "anima";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            net.get_param_tensors(tensors, prefix + ".net");
        }

        static std::vector<float> gen_1d_rope_pe_vec(int64_t seq_len, int dim, float theta = 10000.f) {
            std::vector<float> pos(seq_len);
            for (int64_t i = 0; i < seq_len; i++) {
                pos[i] = static_cast<float>(i);
            }
            auto rope_emb = Rope::rope(pos, dim, theta);
            return Rope::flatten(rope_emb);
        }

        static float calc_ntk_factor(float extrapolation_ratio, int axis_dim) {
            if (extrapolation_ratio == 1.0f || axis_dim <= 2) {
                return 1.0f;
            }
            return std::pow(extrapolation_ratio, static_cast<float>(axis_dim) / static_cast<float>(axis_dim - 2));
        }

        static Rope::Embedding gen_anima_image_pe_vec(int bs,
                                                      int h,
                                                      int w,
                                                      int patch_size,
                                                      int theta,
                                                      const std::vector<int>& axes_dim,
                                                      float h_extrapolation_ratio,
                                                      float w_extrapolation_ratio,
                                                      float t_extrapolation_ratio,
                                                      const std::vector<ggml_tensor*>& ref_latents) {
            Rope::Embedding result;
            result.batch_size = bs;
            result.ids        = Rope::gen_flux_ids(h,
                                                   w,
                                                   patch_size,
                                                   bs,
                                                   static_cast<int>(axes_dim.size()),
                                                   0,
                                                   {},
                                                   ref_latents,
                                                   Rope::RefIndexMode::FIXED,
                                                   1.0f,
                                                   false, &result.positions);

            std::vector<float> axis_thetas = {
                static_cast<float>(theta) * calc_ntk_factor(t_extrapolation_ratio, axes_dim[0]),
                static_cast<float>(theta) * calc_ntk_factor(h_extrapolation_ratio, axes_dim[1]),
                static_cast<float>(theta) * calc_ntk_factor(w_extrapolation_ratio, axes_dim[2]),
            };
            result.values = Rope::embed_nd(result.ids, bs, axis_thetas, axes_dim, result.layout, &result.frequencies);
            return result;
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                                 const sd::Tensor<float>& timesteps_tensor,
                                 const sd::Tensor<float>& context_tensor                  = {},
                                 const sd::Tensor<int32_t>& t5_ids_tensor                 = {},
                                 const sd::Tensor<float>& t5_weights_tensor               = {},
                                 const std::vector<sd::Tensor<float>>& ref_latents_tensor = {},
                                 const SnapRefRun* snapref                                = nullptr,
                                 const sd::Tensor<float>* mod_table                       = nullptr,
                                 const sd::Tensor<float>* text_sinks                      = nullptr) {
            ggml_tensor* x          = make_input(x_tensor);
            ggml_tensor* timesteps  = make_input(timesteps_tensor);
            ggml_tensor* context    = make_optional_input(context_tensor);
            ggml_tensor* t5_ids     = make_optional_input(t5_ids_tensor);
            ggml_tensor* t5_weights = make_optional_input(t5_weights_tensor);
            std::vector<ggml_tensor*> ref_latents;
            ref_latents.reserve(ref_latents_tensor.size());
            for (const auto& ref_latent_tensor : ref_latents_tensor) {
                ref_latents.push_back(make_input(ref_latent_tensor));
            }
            GGML_ASSERT(x->ne[3] == 1);
            ggml_cgraph* gf = new_graph_custom(ANIMA_GRAPH_SIZE);

            int64_t pad_h = (config.patch_size - x->ne[1] % config.patch_size) % config.patch_size;
            int64_t pad_w = (config.patch_size - x->ne[0] % config.patch_size) % config.patch_size;
            int64_t h_pad = x->ne[1] + pad_h;
            int64_t w_pad = x->ne[0] + pad_w;

            sd::PECacheKey image_pe_key("anima.image_pe");
            image_pe_key.add(h_pad).add(w_pad).add(config.patch_size).add(config.theta).add(config.axes_dim).add(config.head_dim);
            image_pe_key.add_shapes(ref_latents).add(circular_x_enabled).add(circular_y_enabled);
            auto image_pe = (snapref && snapref->image_pe) ? make_input(*snapref->image_pe) : make_input(pe_cache_.get_or_create(image_pe_key, [&]() {
                auto image_pe_vec     = finish_rope_pe(gen_anima_image_pe_vec(1,
                                                                              static_cast<int>(h_pad),
                                                                              static_cast<int>(w_pad),
                                                                              static_cast<int>(config.patch_size),
                                                                              config.theta,
                                                                              config.axes_dim,
                                                                              4.0f,
                                                                              4.0f,
                                                                              1.0f,
                                                                              ref_latents));
                int64_t image_pos_len = static_cast<int64_t>(image_pe_vec.size()) / (2 * 2 * (config.head_dim / 2));
                return sd::Tensor<float>({2, 2, config.head_dim / 2, image_pos_len}, std::move(image_pe_vec));
            }));

            ggml_tensor* adapter_q_pe = nullptr;
            ggml_tensor* adapter_k_pe = nullptr;
            if (t5_ids != nullptr) {
                int64_t target_len = t5_ids->ne[0];
                int64_t source_len = context->ne[1];

                sd::PECacheKey q_key("anima.adapter_q_pe");
                q_key.add(target_len);
                adapter_q_pe = make_input(pe_cache_.get_or_create(q_key, [&]() {
                    return sd::Tensor<float>({2, 2, 32, target_len}, gen_1d_rope_pe_vec(target_len, 64, 10000.f));
                }));
                sd::PECacheKey k_key("anima.adapter_k_pe");
                k_key.add(source_len);
                adapter_k_pe = make_input(pe_cache_.get_or_create(k_key, [&]() {
                    return sd::Tensor<float>({2, 2, 32, source_len}, gen_1d_rope_pe_vec(source_len, 64, 10000.f));
                }));
            }

            SnapRefAttention attn;
            const SnapRefAttention* attn_ptr = nullptr;
            if (snapref && snapref->use_attn) {
                attn = snapref->attn;
                if (snapref->mask) {
                    attn.mask = make_input(*snapref->mask);
                }
                for (const auto* pe : snapref->ref_pe) attn.ref_pe.push_back(make_input(*pe));
                attn_ptr = &attn;
            }
            auto runner_ctx = get_context(gf);
            auto out        = net.forward(&runner_ctx,
                                          x,
                                          timesteps,
                                          context,
                                          image_pe,
                                          t5_ids,
                                          t5_weights,
                                          adapter_q_pe,
                                          adapter_k_pe,
                                          ref_latents,
                                          snapref ? snapref->lora : nullptr,
                                          attn_ptr,
                                          snapref ? snapref->mode_embed : nullptr,
                                          mod_table ? make_input(*mod_table) : nullptr,
                                          mod_table ? &lowmem_.stream : nullptr,
                                          text_sinks && !text_sinks->empty() ? make_input(*text_sinks) : nullptr);

            ggml_build_forward_expand(gf, out);
            return gf;
        }

        // The text is padded to 512 rows with zeros. K and V of a zero row are zero (no bias, RMS norm), so each one adds
        // exp(0) = 1 to the softmax sum of cross-attention and nothing to its result. Drops these rows from the text and
        // returns what stands for all of them: one sink per head with the score ln(rows dropped).
        sd::Tensor<float> trim_padding(sd::Tensor<float>& text) {
            static const bool on = [] {
                const char* e = std::getenv("SD_ANIMA_TRIM_TEXT");
                return e == nullptr || std::string(e) != "0";
            }();
            const auto shape = text.shape();
            if (!on || attention_type() != SDAttentionType::FLASH || !sd_backend_is_cpu(runtime_backend) || shape.size() < 2 ||
                text.numel() != shape[0] * shape[1]) {
                return {};
            }
            const int64_t width = shape[0], rows = shape[1];
            const auto* data = text.data();
            int64_t kept     = rows;
            while (kept > 1 && std::all_of(data + (kept - 1) * width, data + kept * width, [](float v) { return v == 0.0f; })) kept--;
            if (kept == rows) return {};
            auto kept_shape = shape;
            kept_shape[1]   = kept;
            text            = sd::Tensor<float>(kept_shape, std::vector<float>(data, data + kept * width));
            LOG_INFO("Anima: %d of %d text rows are padding and left out", int(rows - kept), int(rows));
            const int64_t heads = config.num_heads;
            return sd::Tensor<float>({heads}, std::vector<float>(size_t(heads), std::log(float(rows - kept))));
        }

        // Runs once what does not depend on the image (the LLM adapter, the adaLN modulations of every step), then lets
        // go of those weights, so that sampling keeps only the blocks' own weights in memory. Same operations, same result.
        bool lowmem_prepare(int n_threads,
                            const sd::Tensor<float>& timesteps,
                            const sd::Tensor<float>& context,
                            const sd::Tensor<int32_t>& t5_ids,
                            const sd::Tensor<float>& t5_weights,
                            const sd::Tensor<float>** table,
                            const sd::Tensor<float>** adapted,
                            const sd::Tensor<float>** sinks) {
            if (timesteps.numel() != 1 || context.empty()) return false;
            bool ran = false;
            if (t5_ids.empty()) {
                *adapted = &context;
            } else {
                uint64_t key = LowMemState::digest(context.data(), context.numel() * sizeof(float), 1469598103934665603ull);
                key          = LowMemState::digest(t5_ids.data(), t5_ids.numel() * sizeof(int32_t), key);
                if (!t5_weights.empty()) key = LowMemState::digest(t5_weights.data(), t5_weights.numel() * sizeof(float), key);
                auto it = lowmem_.contexts.find(key);
                if (it == lowmem_.contexts.end()) {
                    auto graph = [&]() -> ggml_cgraph* {
                        ggml_cgraph* gf = new_graph_custom(ANIMA_GRAPH_SIZE);
                        auto c          = make_input(context);
                        auto ids        = make_input(t5_ids);
                        auto w          = make_optional_input(t5_weights);
                        int64_t tl = ids->ne[0], sl = c->ne[1];
                        auto q   = make_input(pe_cache_.get_or_create(sd::PECacheKey("anima.adapter_q_pe").add(tl), [&]() {
                            return sd::Tensor<float>({2, 2, 32, tl}, gen_1d_rope_pe_vec(tl, 64, 10000.f));
                        }));
                        auto k   = make_input(pe_cache_.get_or_create(sd::PECacheKey("anima.adapter_k_pe").add(sl), [&]() {
                            return sd::Tensor<float>({2, 2, 32, sl}, gen_1d_rope_pe_vec(sl, 64, 10000.f));
                        }));
                        auto ctx = get_context(gf);
                        ggml_build_forward_expand(gf, net.adapt_context(&ctx, c, ids, w, q, k));
                        return gf;
                    };
                    auto out = take_or_empty(GGMLRunner::compute(graph, n_threads, false));
                    if (out.empty()) return false;
                    if (lowmem_.contexts.size() >= 8) lowmem_.contexts.clear();
                    if (lowmem_.sinks.size() >= 8) lowmem_.sinks.clear();
                    lowmem_.sinks[key] = trim_padding(out);
                    it  = lowmem_.contexts.emplace(key, std::move(out)).first;
                    ran = true;
                }
                *adapted = &it->second;
                *sinks   = &lowmem_.sinks[key];
            }
            std::vector<float> todo = lowmem_schedule();
            todo.push_back(timesteps.values()[0]);
            if (lowmem_.tables.count(todo.back()) == 0) {
                lowmem_.tables.clear();
                for (float t : todo) {
                    if (lowmem_.tables.count(t)) continue;
                    auto ts    = sd::Tensor<float>::from_vector({t});
                    auto graph = [&]() -> ggml_cgraph* {
                        ggml_cgraph* gf = new_graph_custom(ANIMA_GRAPH_SIZE);
                        auto in         = make_input(ts);
                        auto ctx        = get_context(gf);
                        ggml_build_forward_expand(gf, net.modulation_table(&ctx, in));
                        return gf;
                    };
                    auto out = take_or_empty(GGMLRunner::compute(graph, n_threads, false));
                    if (out.empty()) return false;
                    lowmem_.tables.emplace(t, std::move(out));
                    ran = true;
                }
            }
            *table = &lowmem_.tables.at(timesteps.values()[0]);
            if (ran) {
                std::map<std::string, ggml_tensor*> params;
                net.get_param_tensors(params, "");
                size_t mapped = 0;
                for (const auto& [n, f] : snapref_files_) mapped += f->bytes();
                lowmem_.after_prepare(params, int(config.num_layers), mapped);
            }
            return true;
        }

        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timesteps,
                                  const sd::Tensor<float>& context                  = {},
                                  const sd::Tensor<int32_t>& t5_ids                 = {},
                                  const sd::Tensor<float>& t5_weights               = {},
                                  const std::vector<sd::Tensor<float>>& ref_latents = {},
                                  const SnapRefRun* snapref                         = nullptr) {
            if ((snapref == nullptr || snapref->attn.mode != SnapRefAttention::Mode::RECORD) && LowMemState::enabled()) {
                const sd::Tensor<float>* table   = nullptr;
                const sd::Tensor<float>* adapted = nullptr;
                const sd::Tensor<float>* sinks   = nullptr;
                if (lowmem_prepare(n_threads, timesteps, context, t5_ids, t5_weights, &table, &adapted, &sinks)) {
                    auto graph = [&]() -> ggml_cgraph* {
                        return build_graph(x, timesteps, *adapted, {}, {}, ref_latents, snapref, table, sinks);
                    };
                    return restore_trailing_singleton_dims(GGMLRunner::compute(graph, n_threads, false), x.dim());
                }
            }
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(x, timesteps, context, t5_ids, t5_weights, ref_latents, snapref);
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), x.dim());
        }

        static ggml_type snapref_lora_type(const std::string& name) {
            if (name == "f32") return GGML_TYPE_F32;
            if (name == "f16") return GGML_TYPE_F16;
            if (name == "bf16") return GGML_TYPE_BF16;
            if (name == "q8_0" || name.empty()) return GGML_TYPE_Q8_0;
            LOG_WARN("SnapRef: unknown LoRA type '%s', using q8_0", name.c_str());
            return GGML_TYPE_Q8_0;
        }

        static uint64_t snapref_digest(const sd::Tensor<float>& t, uint64_t h) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(t.data());
            const size_t n    = size_t(t.numel()) * sizeof(float);
            for (size_t i = 0; i < n; ++i) {
                h = (h ^ bytes[i]) * 1099511628211ull;
            }
            for (auto d : t.shape()) {
                h = (h ^ uint64_t(d)) * 1099511628211ull;
            }
            return h;
        }

        bool snapref_has_cache(const std::string& name, int64_t len) {
            for (int i = 0; i < config.num_layers; ++i) {
                const auto base = name + "." + std::to_string(i);
                auto k          = get_cache_tensor_by_name(base + ".k");
                auto v          = get_cache_tensor_by_name(base + ".v");
                if (k == nullptr || v == nullptr || k->ne[1] != len || v->ne[1] != len) {
                    return false;
                }
            }
            return true;
        }

        sd::Tensor<float> snapref_compute(int n_threads,
                                          const DiffusionParams& diffusion_params,
                                          const AnimaDiffusionExtra* extra,
                                          const std::vector<sd::Tensor<float>>& refs) {
            const auto& sp = *extra->snapref;
            const auto& x  = *diffusion_params.x;
            const ggml_type tgt_type = snapref_lora_type(sp.lora_type);
            if (!snapref_adapter_ || snapref_adapter_->path != sp.path) {
                snapref_tgt_.release();
                snapref_adapter_ = std::make_unique<SnapRefAdapter>();
                if (!snapref_adapter_->open(sp.path)) {
                    snapref_adapter_.reset();
                    return {};
                }
                if (snapref_adapter_->mode_row(sp.mode) < 0) {
                    LOG_ERROR("SnapRef: %s has no mode '%s'", sp.path.c_str(), sp.mode.c_str());
                    snapref_adapter_.reset();
                    return {};
                }
                LOG_INFO("SnapRef: adapter %s (run %s, ref_t %d)", sp.path.c_str(),
                         snapref_adapter_->meta.value("run", std::string("?")).c_str(), snapref_adapter_->ref_t);
            }
            auto& adapter = *snapref_adapter_;
            if (!snapref_tgt_.loaded() || snapref_tgt_type_ != tgt_type) {
                if (!snapref_tgt_.load(adapter, "tgt", int(config.num_layers), tgt_type, -1, n_threads)) {
                    return {};
                }
                snapref_tgt_type_ = tgt_type;
                LOG_INFO("SnapRef: target LoRA loaded (%s, %.1f MB)", ggml_type_name(tgt_type), snapref_tgt_.bytes / 1048576.0);
            }
            const int64_t W = x.shape()[0], H = x.shape()[1];
            uint64_t key    = 1469598103934665603ull;
            for (char c : sp.cache_id + "|" + sp.path + "|" + sp.ref_lora_type + "|") key = (key ^ uint64_t(uint8_t(c))) * 1099511628211ull;
            for (char c : sp.mode) key = (key ^ uint64_t(uint8_t(c))) * 1099511628211ull;
            if (sp.context) key = snapref_digest(*sp.context, key);
            const std::string name = "anima.snapref." + std::to_string(key);
            const ggml_type kv_type = GGML_TYPE_F16;

            const char* cache_dir   = getenv("SD_SNAPREF_CACHE");
            const bool use_files    = cache_dir != nullptr && *cache_dir != 0 && !sp.cache_id.empty();
            const int64_t kv_dim    = config.hidden_size;

            std::vector<int64_t> lengths;
            std::vector<sd::Tensor<float>> ref_pes;
            for (size_t r = 0; r < refs.size(); ++r) {
                const auto& ref        = refs[r];
                const int64_t rw = ref.shape()[0], rh = ref.shape()[1];
                const int64_t hp = (rh + config.patch_size - 1) / config.patch_size;
                const int64_t wp = (rw + config.patch_size - 1) / config.patch_size;
                lengths.push_back(hp * wp);
                const std::string ref_name = name + "." + std::to_string(snapref_digest(ref, 1469598103934665603ull)) + "." + std::to_string(r);
                // RoPE of the reference: t = ref_t, centred on the target (SnapRef _encode_reference)
                const double h0d = std::nearbyint(double(H / 2) / 2.0 - double(hp) / 2.0);
                const double w0d = std::nearbyint(double(W / 2) / 2.0 - double(wp) / 2.0);
                Rope::Embedding emb;
                emb.batch_size = 1;
                emb.ids        = Rope::gen_flux_img_ids(int(rh), int(rw),
                                                        config.patch_size, 1, 3, adapter.ref_t, int(h0d), int(w0d), false, &emb.positions);
                std::vector<float> thetas = {
                    static_cast<float>(config.theta) * calc_ntk_factor(1.0f, config.axes_dim[0]),
                    static_cast<float>(config.theta) * calc_ntk_factor(4.0f, config.axes_dim[1]),
                    static_cast<float>(config.theta) * calc_ntk_factor(4.0f, config.axes_dim[2]),
                };
                emb.values        = Rope::embed_nd(emb.ids, 1, thetas, config.axes_dim, emb.layout, &emb.frequencies);
                auto pe_values    = finish_rope_pe(std::move(emb));
                const int64_t len = int64_t(pe_values.size()) / (2 * 2 * (config.head_dim / 2));
                ref_pes.emplace_back(std::vector<int64_t>{2, 2, config.head_dim / 2, len}, std::move(pe_values));
                if (snapref_files_.count(ref_name) || snapref_has_cache(ref_name, hp * wp)) {
                    continue;
                }
                std::string file;
                if (use_files) {
                    char hex[40];
                    snprintf(hex, sizeof(hex), "%016llx-%zu", (unsigned long long)snapref_digest(ref, key), r);
                    file        = std::string(cache_dir) + "/" + hex + ".snapref";
                    auto mapped = std::make_unique<SnapRefFile>();
                    std::map<std::string, ggml_tensor*> tensors;
                    if (mapped->open(file, sp.cache_id, ref_name, int(config.num_layers), kv_dim, hp * wp, tensors)) {
                        snapref_file_kv_.insert(tensors.begin(), tensors.end());
                        snapref_files_[ref_name] = std::move(mapped);
                        LOG_INFO("SnapRef: reference %zu loaded from %s", r, file.c_str());
                        continue;
                    }
                }
                const int64_t t0 = ggml_time_ms();
                SnapRefStreamWeights ref_lora;
                const int row = adapter.mode_row(sp.mode);
                if (!ref_lora.load(adapter, "ref", int(config.num_layers), snapref_lora_type(sp.ref_lora_type), row, n_threads)) {
                    return {};
                }
                LOG_INFO("SnapRef: reference LoRA loaded (%s, %.1f MB)", ggml_type_name(snapref_lora_type(sp.ref_lora_type)), ref_lora.bytes / 1048576.0);
                SnapRefRun run;
                run.lora            = &ref_lora.blocks;
                run.use_attn        = true;
                run.attn.mode       = SnapRefAttention::Mode::RECORD;
                run.attn.name       = ref_name;
                run.attn.type       = kv_type;
                run.mode_embed      = ref_lora.mode_embed;
                run.image_pe        = &ref_pes.back();
                auto zero_t         = sd::Tensor<float>::from_vector({0.f});
                static const std::vector<sd::Tensor<float>> no_refs;

                // Scope the prototype to a single CPU reference without raw
                // debugging; fallback to the original recording path on error.
                std::unique_ptr<SnapRefFile> direct;
                std::map<std::string, ggml_tensor*> direct_tensors;
                std::set<std::string> direct_keys;
                const char* direct_flag = getenv("SD_SNAPREF_DIRECT_CAPTURE");
                if (use_files && refs.size() == 1 && sd_backend_is_cpu(runtime_backend) &&
                    run.attn.type == GGML_TYPE_F16 && (direct_flag == nullptr || std::string(direct_flag) != "0") &&
                    !getenv("SD_SNAPREF_DUMP")) {
                    try {
                        direct = std::make_unique<SnapRefFile>();
                        if (!direct->create_direct(file, sp.cache_id, ref_name, int(config.num_layers),
                                                   kv_dim, hp * wp, direct_tensors) ||
                            std::any_of(direct_tensors.begin(), direct_tensors.end(), [&](const auto& kv) {
                                return snapref_file_kv_.count(kv.first) != 0;
                            })) {
                            direct.reset();
                            direct_tensors.clear();
                        }
                    } catch (const std::bad_alloc&) {
                        direct.reset();
                        direct_tensors.clear();
                    }
                    if (direct) {
                        run.attn.record_files = &direct_tensors;
                        run.attn.record_keys = &direct_keys;
                    }
                }

                auto record = [&]() {
                    return compute(n_threads, ref, zero_t, tensor_or_empty(sp.context),
                                   tensor_or_empty(sp.t5_ids), tensor_or_empty(sp.t5_weights), no_refs, &run);
                };
                auto finish_direct_record = [&]() {
                    run.attn.record_files = nullptr;
                    run.attn.record_keys = nullptr;
                    runner_end();  // no graph/workspace may retain a writable mapping
                };
                auto rec = [&]() {
                    try {
                        return record();
                    } catch (...) {
                        if (direct) finish_direct_record();
                        throw;
                    }
                }();
                bool direct_saved = false;
                if (direct) {
                    finish_direct_record();  // before read-only protection or unmapping
                    if (!rec.empty() && direct_keys.size() == size_t(config.num_layers) * 2 &&
                        direct_keys.size() == direct_tensors.size() &&
                        !snapref_files_.count(ref_name) && direct->commit_direct(file)) {
                        LOG_INFO("SnapRef: directly recorded %zu tensors into %s", direct_keys.size(), file.c_str());
                        // Own the mapping before transferring its pointers. With
                        // prechecked disjoint keys, merge transfers map nodes
                        // without allocating or replacing any existing pointer.
                        snapref_files_.emplace(ref_name, std::move(direct));
                        snapref_file_kv_.merge(direct_tensors);
                        direct_saved = true;
                    } else {
                        LOG_WARN("SnapRef: direct capture incomplete, retrying original reference path");
                        direct.reset();
                        direct_tensors.clear();
                        rec = record();
                    }
                }
                if (rec.empty() || (!direct_saved && !snapref_has_cache(ref_name, hp * wp))) {
                    LOG_ERROR("SnapRef: the reference pass failed");
                    return {};
                }
                if (const char* dump = getenv("SD_SNAPREF_DUMP")) {  // debugging: raw float32 files
                    auto write = [&](const std::string& file, const float* data, size_t n) {
                        FILE* f = fopen((std::string(dump) + "/" + file).c_str(), "wb");
                        if (f) { fwrite(data, sizeof(float), n, f); fclose(f); }
                    };
                    write("ref_latent.f32", ref.data(), size_t(ref.numel()));
                    if (sp.context) write("context.f32", sp.context->data(), size_t(sp.context->numel()));
                    if (sp.t5_ids) {
                        std::vector<float> ids(sp.t5_ids->data(), sp.t5_ids->data() + sp.t5_ids->numel());
                        write("t5_ids.f32", ids.data(), ids.size());
                    }
                    for (int b : {0, 13, int(config.num_layers) - 1}) {
                        for (const char* part : {"k", "v"}) {
                            auto t = get_cache_tensor_by_name(ref_name + "." + std::to_string(b) + "." + part);
                            std::vector<uint8_t> raw(ggml_nbytes(t));
                            ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                            std::vector<float> v(ggml_nelements(t));
                            if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t*)raw.data(), v.data(), v.size());
                            else memcpy(v.data(), raw.data(), raw.size());
                            write("kv_" + std::to_string(b) + "_" + part + ".f32", v.data(), v.size());
                        }
                    }
                    LOG_INFO("SnapRef: dumped to %s (ref latent %lld x %lld x %lld)", dump, (long long)ref.shape()[0], (long long)ref.shape()[1], (long long)ref.shape()[2]);
                }
                LOG_INFO("SnapRef: reference %zu encoded (%lldx%lld latent, %lld tokens) in %.2fs", r,
                         (long long)rw, (long long)rh, (long long)(hp * wp), (ggml_time_ms() - t0) / 1000.0);
                if (use_files && !direct_saved) {
                    const bool saved = SnapRefFile::save(file, sp.cache_id, int(config.num_layers), kv_dim, hp * wp, [&](const std::string& part) {
                        return get_cache_tensor_by_name(ref_name + "." + part);
                    });
                    if (saved) {
                        LOG_INFO("SnapRef: reference %zu saved to %s", r, file.c_str());
                        auto mapped = std::make_unique<SnapRefFile>();
                        std::map<std::string, ggml_tensor*> tensors;
                        if (mapped->open(file, sp.cache_id, ref_name, int(config.num_layers), kv_dim, hp * wp, tensors)) {
                            snapref_file_kv_.insert(tensors.begin(), tensors.end());
                            snapref_files_[ref_name] = std::move(mapped);
                        }
                    } else {
                        LOG_WARN("SnapRef: cannot save the reference to %s", file.c_str());
                    }
                }
            }
            if (use_files && snapref_files_.size() >= refs.size()) {
                free_cache_ctx_and_buffer();  // every reference is mapped from its file
            }
            SnapRefRun run;
            run.lora = &snapref_tgt_.blocks;
            sd::Tensor<float> mask;
            if (sp.read_reference) {
                run.use_attn         = true;
                run.attn.mode        = SnapRefAttention::Mode::ATTEND;
                run.attn.ref_lengths = lengths;
                run.attn.type        = kv_type;
                run.attn.files       = &snapref_file_kv_;
                for (const auto& pe : ref_pes) run.ref_pe.push_back(&pe);
                for (size_t r = 0; r < refs.size(); ++r) {
                    run.attn.ref_names.push_back(name + "." + std::to_string(snapref_digest(refs[r], 1469598103934665603ull)) + "." + std::to_string(r));
                }
                bool biased = false;
                for (float w : sp.strengths) biased |= (w != 1.f);
                if (biased) {
                    int64_t total = 0;
                    for (auto l : lengths) total += l;
                    const int64_t n_kv = total + (W / config.patch_size) * (H / config.patch_size);
                    mask               = sd::Tensor<float>::zeros({n_kv, 1});
                    int64_t pos        = 0;
                    for (size_t r = 0; r < lengths.size(); ++r) {
                        const float w    = r < sp.strengths.size() ? sp.strengths[r] : 1.f;
                        const float bias = w > 0.f ? std::log(w) : -INFINITY;
                        for (int64_t i = 0; i < lengths[r]; ++i) mask[pos + i] = bias;
                        pos += lengths[r];
                    }
                    run.mask = &mask;
                }
            }
            static const std::vector<sd::Tensor<float>> no_refs;
            return compute(n_threads, x, *diffusion_params.timesteps,
                           tensor_or_empty(diffusion_params.context),
                           tensor_or_empty(extra->t5_ids),
                           tensor_or_empty(extra->t5_weights),
                           no_refs, &run);
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            const auto* extra = diffusion_extra_as<AnimaDiffusionExtra>(diffusion_params);
            static const std::vector<sd::Tensor<float>> empty_ref_latents;
            if (extra->snapref != nullptr && !extra->snapref->path.empty()) {
                const auto& refs = diffusion_params.ref_latents ? *diffusion_params.ref_latents : empty_ref_latents;
                if (refs.empty()) {
                    LOG_ERROR("SnapRef needs a reference image (-r)");
                    return {};
                }
                return snapref_compute(n_threads, diffusion_params, extra, refs);
            }
            return compute(n_threads,
                           *diffusion_params.x,
                           *diffusion_params.timesteps,
                           tensor_or_empty(diffusion_params.context),
                           tensor_or_empty(extra->t5_ids),
                           tensor_or_empty(extra->t5_weights),
                           diffusion_params.ref_latents ? *diffusion_params.ref_latents : empty_ref_latents);
        }
    };
}  // namespace Anima

#endif  // __SD_MODEL_DIFFUSION_ANIMA_HPP__
