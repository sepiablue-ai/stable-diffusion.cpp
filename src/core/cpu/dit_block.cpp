#include "core/cpu/registration.h"
#include "core/ggml_extensions.h"

#ifndef SD_USE_UPSTREAM_GGML
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "../../../ggml/src/ggml-cpu/fast/dit-block.h"

// Recognizes the three parts of an Anima transformer block in a graph and has the CPU backend compute each of them as
// one operation (see ggml/src/ggml-cpu/fast/dit-block.h). A part that looks different in any way is left as it is.
namespace sd_cpu {
    namespace {
        bool is_view(const ggml_tensor* t) {
            return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
        }

        // Through reshapes, and views of a whole tensor
        const ggml_tensor* unreshape(const ggml_tensor* t) {
            while (t && t->src[0] &&
                   (t->op == GGML_OP_RESHAPE ||
                    (t->op == GGML_OP_VIEW && t->type == t->src[0]->type && ggml_nelements(t) == ggml_nelements(t->src[0]) && ggml_is_contiguous(t) &&
                     ggml_is_contiguous(t->src[0]) && t->view_offs == t->src[0]->view_offs))) {
                t = t->src[0];
            }
            return t;
        }

        struct Matcher {
            ggml_tensor* const* nodes;
            int available;
            sd_dit_args args{};
            std::vector<const ggml_tensor*> used;

            bool use(const ggml_tensor* t, ggml_op op) {
                if (!t || t->op != op) return false;
                used.push_back(t);
                return true;
            }

            // a vector out of the modulation: a view, copied to its own tensor
            const ggml_tensor* vector(const ggml_tensor* t) {
                t = unreshape(t);
                if (!t) return nullptr;
                if (t->op == GGML_OP_CONT) {
                    used.push_back(t);
                    t = t->src[0];
                }
                return t && ggml_is_contiguous(t) ? t : nullptr;
            }

            bool lora(const ggml_tensor* t, const ggml_tensor* in, sd_dit_lora& l) {
                l.scale = 1.0f;
                if (t && t->op == GGML_OP_SCALE) {
                    float p[2];
                    std::memcpy(p, t->op_params, sizeof(p));
                    if (p[1] != 0.0f) return false;
                    l.scale = p[0];
                    used.push_back(t);
                    t = t->src[0];
                }
                if (!use(t, GGML_OP_MUL_MAT)) return false;
                l.up        = t->src[0];
                const auto* d = t->src[1];
                if (!use(d, GGML_OP_MUL_MAT)) return false;
                l.down = d->src[0];
                return d->src[1] == in && plain(t) && plain(d);
            }

            // no hint for another way to multiply, no request for another precision
            static bool plain(const ggml_tensor* t) {
                return t->op_params[0] == 0 && t->op_params[1] == 0;
            }

            // t = w * in, plus any number of LoRAs
            bool linear(const ggml_tensor* t, sd_dit_linear& l, const ggml_tensor*& in) {
                std::vector<const ggml_tensor*> extra;
                while (t && t->op == GGML_OP_ADD) {
                    used.push_back(t);
                    extra.push_back(t->src[1]);
                    t = t->src[0];
                }
                if (!use(t, GGML_OP_MUL_MAT) || !plain(t) || extra.size() > SD_DIT_MAX_LORA) return false;
                l.w = t->src[0];
                in  = t->src[1];
                for (size_t i = extra.size(); i-- > 0;) {
                    if (!lora(extra[i], in, l.lora[l.n_lora])) return false;
                    l.n_lora++;
                }
                return true;
            }

            bool rms_norm(const ggml_tensor*& t, const ggml_tensor*& weight, float& eps) {
                if (!use(t, GGML_OP_MUL)) return false;
                const bool first = t->src[0] && t->src[0]->op == GGML_OP_RMS_NORM;
                const auto* n    = first ? t->src[0] : t->src[1];
                weight           = first ? t->src[1] : t->src[0];
                if (!use(n, GGML_OP_RMS_NORM)) return false;
                std::memcpy(&eps, n->op_params, sizeof(eps));
                t = unreshape(n->src[0]);
                return true;
            }

            static bool heads_first(const ggml_tensor* t) {  // [head, heads, tokens] seen as [head, tokens, heads]
                return t && t->op == GGML_OP_PERMUTE && t->op_params[0] == 0 && t->op_params[1] == 2 && t->op_params[2] == 1 && t->op_params[3] == 3;
            }

            bool to_f16(const ggml_tensor*& t) {
                t = unreshape(t);
                if (!t || t->type != GGML_TYPE_F16 || !use(t, GGML_OP_CPY)) return false;
                t = t->src[0];
                return t && t->type == GGML_TYPE_F32;
            }

            bool rope(const ggml_tensor*& t, const ggml_tensor*& pe, int32_t& interleaved) {
                t = unreshape(t);
                if (!t || ggml_ext_op_get(t) != sd_ggml_rope_op() || !sd_ggml_rope_describe(t)) return false;
                used.push_back(t);
                std::memcpy(&interleaved, ggml_ext_op_attributes(t), sizeof(interleaved));
                pe = t->src[1];
                t  = unreshape(t->src[0]);
                return true;
            }

            // keys or values of other pictures, joined in front of t's own: join(first, join(second, ... own))
            bool references(const ggml_tensor*& t, bool keys) {
                int n = 0;
                for (t = unreshape(t); t && t->op == GGML_OP_CONCAT; t = unreshape(t->src[1]), n++) {
                    if (n == SD_DIT_MAX_REFS || t->op_params[0] != (keys ? 1 : 2)) return false;
                    used.push_back(t);
                    const auto* r       = unreshape(t->src[0]);
                    int32_t interleaved = 0;
                    if (keys && (!rope(r, args.refs[n].rope, interleaved) || interleaved != args.rope_interleaved)) return false;
                    if (!r || r->type != GGML_TYPE_F32 || !use(r, GGML_OP_CPY)) return false;  // from F16
                    (keys ? args.refs[n].k : args.refs[n].v) = r->src[0];
                }
                if (keys) args.n_refs = n;
                return n == args.n_refs;
            }

            bool attention(const ggml_tensor* t, const ggml_tensor* m) {
                const auto* a = unreshape(t);
                if (!use(a, GGML_OP_FLASH_ATTN_EXT) || a->src[3] || a->src[5]) return false;
                float p[3];
                std::memcpy(p, a->op_params, sizeof(p));
                if (p[1] != 0.0f || p[2] != 0.0f || (a->op_params[3] != 0 && a->op_params[3] != GGML_PREC_F32)) return false;
                args.attn_scale = p[0];
                args.heads      = static_cast<int>(a->src[0]->ne[2]);
                if (a->src[0]->ne[3] != 1 || a->src[1]->ne[2] != args.heads || a->src[2]->ne[2] != args.heads) return false;
                const ggml_tensor *q = a->src[0], *k = a->src[1], *v = a->src[2], *in = nullptr;
                if (!to_f16(k) || !to_f16(v) || !heads_first(v)) return false;
                v                 = v->src[0];
                const bool rotary = rope(q, args.rope, args.rope_interleaved);
                if (rotary && (!references(k, true) || !references(v, false))) return false;
                if (!linear(unreshape(v), args.v, in)) return false;
                const ggml_tensor* context = in;
                if (rotary) {
                    args.kind              = SD_DIT_SELF_ATTENTION;
                    const ggml_tensor* pe  = nullptr;
                    int32_t interleaved    = 0;
                    if (!rope(k, pe, interleaved) || pe != args.rope || interleaved != args.rope_interleaved || a->src[4] || context != m) return false;
                } else {
                    args.kind    = SD_DIT_CROSS_ATTENTION;
                    args.context = context;
                    args.sinks   = a->src[4];
                    for (const auto** t2 : {&q, &k}) {
                        *t2 = unreshape(*t2);
                        if (!use(*t2, GGML_OP_CONT) || !heads_first((*t2)->src[0])) return false;
                        *t2 = unreshape((*t2)->src[0]->src[0]);
                    }
                }
                if (!rms_norm(q, args.q_norm, args.q_eps) || !rms_norm(k, args.k_norm, args.k_eps)) return false;
                if (!linear(q, args.q, in) || in != m) return false;
                return linear(k, args.k, in) && in == context;
            }

            // The number of nodes from nodes[0], a NORM, to the end of the part it starts, or 0
            int match() {
                const auto* norm = nodes[0];
                const auto* x    = norm->src[0];
                if (norm->op != GGML_OP_NORM || !x || x->type != GGML_TYPE_F32) return 0;
                std::memcpy(&args.norm_eps, norm->op_params, sizeof(float));
                int last = 1;
                while (last < available && !(nodes[last]->op == GGML_OP_ADD && nodes[last]->src[0] == x && nodes[last]->src[1] && nodes[last]->src[1]->op == GGML_OP_MUL)) {
                    if (nodes[last]->op == GGML_OP_NORM || nodes[last]->src[0] == x) return 0;
                    last++;
                }
                if (last == available) return 0;
                auto* end        = nodes[last];
                const auto* gate = end->src[1];
                args.x           = x;
                args.out         = end;
                used             = {norm, end, gate};
                args.gate        = vector(gate->src[1]);
                sd_dit_linear out{};
                const ggml_tensor* in = nullptr;
                if (!args.gate || !linear(unreshape(gate->src[0]), out, in)) return 0;

                // what the part starts from: norm(x) * (1 + scale) + shift
                const ggml_tensor* m = nullptr;
                for (int i = 1; i < last && !m; i++) {
                    if (ggml_ext_op_get(nodes[i]) == sd_ggml_modulate_op() && nodes[i]->src[0] == norm) m = nodes[i];
                }
                if (!m || !sd_ggml_modulate_describe(m) || !m->src[2]) return 0;
                used.push_back(m);
                args.scale = vector(m->src[1]);
                args.shift = vector(m->src[2]);
                if (!args.scale || !args.shift) return 0;

                if (in && in->op == GGML_OP_UNARY && ggml_get_unary_op(in) == GGML_UNARY_OP_GELU) {
                    used.push_back(in);
                    args.kind   = SD_DIT_FEED_FORWARD;
                    args.ff_out = out;
                    if (!linear(in->src[0], args.ff_in, in) || in != m) return 0;
                } else {
                    args.o = out;
                    if (!attention(in, m)) return 0;
                }
                for (int i = 0; i <= last; i++) {
                    if (!is_view(nodes[i]) && std::find(used.begin(), used.end(), nodes[i]) == used.end()) return 0;
                }
                for (const auto* t : used) {
                    if (std::find(nodes, nodes + last + 1, t) == nodes + last + 1) return 0;
                }
                return last + 1;
            }
        };

        const sd_dit_block_api* api = nullptr;

        int block_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* view = const_cast<ggml_cgraph*>(graph);
            Matcher m{ggml_graph_nodes(view) + first, std::min(ggml_graph_n_nodes(view) - first, 400)};
            const int count = m.match();
            return count && api->supports(&m.args) ? count : 0;
        }

        ggml_status block_prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void** state, size_t* bytes, void*) {
            Matcher m{nodes, count};
            if (m.match() != count) return GGML_STATUS_FAILED;
            *bytes = api->workspace_size(&m.args);
            *state = new sd_dit_args(m.args);
            return GGML_STATUS_SUCCESS;
        }

        void block_destroy(void* state, void*) {
            delete static_cast<sd_dit_args*>(state);
        }

        ggml_status block_execute(const ggml_ext_execution_context* context, ggml_tensor* const*, int, void* state, void*) {
            sd_dit_args a = *static_cast<const sd_dit_args*>(state);
            // views may not have been given their address: work it out from the tensors they look into
            ggml_tensor copies[3 + 2 * SD_DIT_MAX_REFS];
            int n           = 0;
            const auto find = [&](const ggml_tensor*& t) {
                if (t->view_src) {
                    copies[n]      = *t;
                    copies[n].data = static_cast<char*>(t->view_src->data) + t->view_offs;
                    t              = &copies[n++];
                }
            };
            find(a.scale);
            find(a.shift);
            find(a.gate);
            for (int r = 0; r < a.n_refs; r++) {
                find(a.refs[r].k);
                find(a.refs[r].v);
            }
            return api->run(context->backend, &a, ggml_backend_buffer_get_base(context->workspace));
        }
    }

    void register_dit_block(ggml_backend_dev_t device) {
        auto get = reinterpret_cast<const sd_dit_block_api* (*)()>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), SD_DIT_BLOCK_API));
        api      = get ? get() : nullptr;
        if (!api) return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.dit_block.cpu.v1";
        desc.op                   = GGML_OP_NORM;
        desc.priority             = 300;
        desc.match                = block_match;
        desc.prepare              = block_prepare;
        desc.destroy              = block_destroy;
        desc.execute              = block_execute;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    }
}
#endif
