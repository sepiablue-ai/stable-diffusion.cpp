#include "core/cpu/registration.h"

#ifndef SD_USE_UPSTREAM_GGML
#include <algorithm>
#include <cstring>
#include <utility>

#include "ggml-ext.h"

#include "../../../ggml/src/ggml-cpu/fast/conv-block.h"

// Recognizes the convolutions of an autoencoder, together with what surrounds them, and has the CPU backend compute each as
// one operation (see ggml/src/ggml-cpu/fast/conv-block.h). Anything that looks different is left as it is.
namespace sd_cpu {
    namespace {
        bool is_view(const ggml_tensor* t) {
            return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
        }

        struct Matcher {
            ggml_tensor* const* nodes;
            int available;
            sd_conv_args args{};
            int at = 0;

            // the next node that computes something, or null
            ggml_tensor* next() {
                do at++;
                while (at < available && is_view(nodes[at]));
                return at < available ? nodes[at] : nullptr;
            }

            // everything after nodes[at] that reads t, directly or through views
            int uses(const ggml_tensor* t) const {
                int n = 0;
                for (int i = at + 1; i < available; i++) {
                    for (const auto* s : nodes[i]->src) {
                        if (s == t) n += is_view(nodes[i]) ? uses(nodes[i]) : 1;
                    }
                }
                return n;
            }

            static const ggml_tensor* unreshape(const ggml_tensor* t) {
                while (t && t->op == GGML_OP_RESHAPE) t = t->src[0];
                return t;
            }

            // the number of nodes from nodes[0] to the end of the convolution, or 0
            int match() {
                const ggml_tensor* t = nodes[0];
                const ggml_tensor* zero = nullptr;
                if (t->op == GGML_OP_SCALE) {  // zeros: a number times 0, repeated
                    float p[2];
                    std::memcpy(p, t->op_params, sizeof(p));
                    if (p[0] != 0.0f || p[1] != 0.0f || ggml_nelements(t) != 1) return 0;
                    const auto* r = next();
                    if (!r || r->op != GGML_OP_REPEAT || r->src[0] != t) return 0;
                    zero = r;
                    t    = next();
                    if (!t || t->op != GGML_OP_CONCAT || t->src[1] != zero) return 0;
                }
                const ggml_tensor* input = nullptr;
                if (t->op == GGML_OP_CONCAT) {
                    if (t->op_params[0] != 2 || t->type != GGML_TYPE_F32) return 0;
                    args.x = t->src[0];
                    if (zero) {
                        args.zeros = zero->ne[2];
                    } else {
                        args.more = t->src[1];
                    }
                    input = t;
                    t     = next();
                }
                if (!t || t->op != GGML_OP_IM2COL || t->type != GGML_TYPE_F16) return 0;
                if (input) {
                    if (t->src[1] != input) return 0;
                } else {
                    args.x = t->src[1];
                }
                args.kernel     = t->src[0];
                args.stride     = t->op_params[0];
                const int pad   = static_cast<int>(args.kernel->ne[0] / 2);
                const int32_t p[] = {args.stride, args.stride, pad, pad, 1, 1, 1};
                if (std::memcmp(p, t->op_params, sizeof(p)) != 0) return 0;

                const auto* m = next();
                if (!m || m->op != GGML_OP_MUL_MAT || unreshape(m->src[0]) != t || unreshape(m->src[1]) != args.kernel || m->op_params[0] || m->op_params[1]) return 0;
                auto* out         = next();
                const auto* turn = out ? out->src[0] : nullptr;
                if (!out || out->op != GGML_OP_CONT || !turn || turn->op != GGML_OP_PERMUTE || turn->op_params[0] != 0 || turn->op_params[1] != 1 ||
                    turn->op_params[2] != 3 || turn->op_params[3] != 2 || unreshape(turn->src[0]) != m) {
                    return 0;
                }
                // bias, residual connection and ReLU, as far as nobody else needs the value before them
                int last            = at;
                const auto extend = [&](ggml_op op) -> ggml_tensor* {
                    if (uses(out) != 1) return nullptr;
                    auto* n = next();
                    return n && n->op == op && n->type == GGML_TYPE_F32 && ggml_are_same_shape(n, out) ? n : nullptr;
                };
                const auto accept = [&](ggml_tensor* n) {
                    out  = n;
                    last = at;
                };
                auto* n = extend(GGML_OP_ADD);
                if (n && n->src[0] == out && n->src[1]->ne[0] == 1 && n->src[1]->ne[1] == 1 && ggml_nelements(n->src[1]) == out->ne[2]) {
                    args.bias = n->src[1];
                    accept(n);
                    n = extend(GGML_OP_ADD);
                }
                if (n && (n->src[0] == out || n->src[1] == out) && n->src[0] != n->src[1]) {
                    const auto* other = n->src[0] == out ? n->src[1] : n->src[0];
                    if (ggml_are_same_shape(other, out) && other->type == GGML_TYPE_F32) {
                        args.skip = other;
                        accept(n);
                    }
                }
                at = last;
                n  = extend(GGML_OP_UNARY);
                if (n && ggml_get_unary_op(n) == GGML_UNARY_OP_RELU && n->src[0] == out) {
                    args.relu = true;
                    accept(n);
                }
                args.out = out;
                return last + 1;
            }
        };

        const sd_conv_block_api* api = nullptr;

        int block_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* view = const_cast<ggml_cgraph*>(graph);
            Matcher m{ggml_graph_nodes(view) + first, ggml_graph_n_nodes(view) - first};
            const int count = m.match();
            return count && api->supports(&m.args) ? count : 0;
        }

        ggml_status block_prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void** state, size_t* bytes, void*) {
            Matcher m{nodes, count};
            if (m.match() != count) return GGML_STATUS_FAILED;
            *bytes = api->workspace_size(&m.args);
            *state = new sd_conv_args(m.args);
            return GGML_STATUS_SUCCESS;
        }

        void block_destroy(void* state, void*) {
            delete static_cast<sd_conv_args*>(state);
        }

        ggml_status block_execute(const ggml_ext_execution_context* context, ggml_tensor* const*, int, void* state, void*) {
            sd_conv_args a = *static_cast<const sd_conv_args*>(state);
            // views inside the convolution are not given an address: work it out from the tensors they look into
            ggml_tensor copies[5];
            int n = 0;
            for (const ggml_tensor** t : {&a.x, &a.more, &a.kernel, &a.bias, &a.skip}) {
                if (*t && (*t)->view_src) {
                    copies[n]      = **t;
                    copies[n].data = static_cast<char*>((*t)->view_src->data) + (*t)->view_offs;
                    *t             = &copies[n++];
                }
            }
            return api->run(context->backend, &a, ggml_backend_buffer_get_base(context->workspace));
        }
    }

    void register_conv_block(ggml_backend_dev_t device) {
        auto get = reinterpret_cast<const sd_conv_block_api* (*)()>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), SD_CONV_BLOCK_API));
        api      = get ? get() : nullptr;
        if (!api || !api->available()) {
            api = nullptr;
            return;
        }
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.priority             = 300;
        desc.match                = block_match;
        desc.prepare              = block_prepare;
        desc.destroy              = block_destroy;
        desc.execute              = block_execute;
        // the operation a convolution starts with here: zeros or another frame to join, or neither
        const std::pair<ggml_op, const char*> starts[] = {
            {GGML_OP_SCALE, "sd.conv_block_zeros.cpu.v1"}, {GGML_OP_CONCAT, "sd.conv_block_concat.cpu.v1"}, {GGML_OP_IM2COL, "sd.conv_block.cpu.v1"}};
        for (const auto& [op, name] : starts) {
            desc.op   = op;
            desc.name = name;
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        }
    }

    bool has_conv_block() { return api != nullptr; }
}

bool sd_ggml_has_conv_block() { return sd_cpu::has_conv_block(); }
#else
bool sd_ggml_has_conv_block() { return false; }
#endif
