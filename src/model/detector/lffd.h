#ifndef __SD_MODEL_DETECTOR_LFFD_H__
#define __SD_MODEL_DETECTOR_LFFD_H__

#include <array>
#include <map>
#include <memory>
#include <string>

#include "core/ggml_runner.h"
#include "model/common/ggml_block.hpp"

// LFFD (A Light and Fast Face Detector for Edge Devices), the five-scale network of
// cheese-roll/light-anime-face-detector (MIT). Convolutions, additions and ReLU only.
// Input: RGB in 0..1. Output: [anchors, 6]: two class logits (face first) and four box distances.
class LFFDModel : public GGMLBlock {
    void add(const std::string& name, int in, int out, int kernel, int stride, int padding) {
        blocks["lffd." + name] = std::make_shared<Conv2d>(in, out, std::pair<int, int>{kernel, kernel}, std::pair<int, int>{stride, stride}, std::pair<int, int>{padding, padding});
    }

    ggml_tensor* conv(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
        return std::dynamic_pointer_cast<Conv2d>(blocks["lffd." + name])->forward(ctx, x);
    }

    // relu -> conv a -> relu -> conv b, added to x
    ggml_tensor* residual(GGMLRunnerContext* ctx, int a, ggml_tensor* x) {
        auto y = conv(ctx, "conv" + std::to_string(a), ggml_relu(ctx->ggml_ctx, x));
        y      = conv(ctx, "conv" + std::to_string(a + 1), ggml_relu(ctx->ggml_ctx, y));
        return ggml_add(ctx->ggml_ctx, x, y);
    }

    ggml_tensor* head(GGMLRunnerContext* ctx, int layer, ggml_tensor* x) {
        const std::string base = "conv" + std::to_string(layer);
        auto relu              = [&](ggml_tensor* t) { return ggml_relu(ctx->ggml_ctx, t); };
        auto shared            = relu(conv(ctx, base + "_1", relu(x)));
        auto score             = conv(ctx, base + "_3_score", relu(conv(ctx, base + "_2_score", shared)));
        auto box               = conv(ctx, base + "_3_bbox", relu(conv(ctx, base + "_2_bbox", shared)));
        auto out               = ggml_concat(ctx->ggml_ctx, score, box, 2);
        return ggml_reshape_2d(ctx->ggml_ctx, out, out->ne[0] * out->ne[1], 6);
    }

public:
    static constexpr std::array<int, 5> heads = {8, 11, 14, 17, 20};

    LFFDModel() {
        add("conv1", 3, 64, 3, 2, 0);
        add("conv2", 64, 64, 3, 2, 0);
        for (int i = 3; i <= 8; ++i)
            add("conv" + std::to_string(i), 64, 64, 3, 1, 1);
        for (int first : {9, 12, 15, 18}) {
            const int out = first < 15 ? 64 : 128;
            add("conv" + std::to_string(first), first <= 15 ? 64 : 128, out, 3, 2, 0);
            add("conv" + std::to_string(first + 1), out, out, 3, 1, 1);
            add("conv" + std::to_string(first + 2), out, out, 3, 1, 1);
        }
        for (int layer : heads) {
            const std::string base = "conv" + std::to_string(layer);
            add(base + "_1", layer < 17 ? 64 : 128, 128, 1, 1, 0);
            for (const char* kind : {"score", "bbox"}) {
                add(base + "_2_" + kind, 128, 128, 1, 1, 0);
                add(base + "_3_" + kind, 128, kind[0] == 's' ? 2 : 4, 1, 1, 0);
            }
        }
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        x        = conv(ctx, "conv2", ggml_relu(ctx->ggml_ctx, conv(ctx, "conv1", x)));
        x        = residual(ctx, 7, residual(ctx, 5, residual(ctx, 3, x)));
        auto out = head(ctx, 8, x);
        for (int first : {9, 12, 15, 18}) {
            x   = residual(ctx, first + 1, conv(ctx, "conv" + std::to_string(first), ggml_relu(ctx->ggml_ctx, x)));
            out = ggml_concat(ctx->ggml_ctx, out, head(ctx, first + 2, x), 0);
        }
        return out;
    }
};

struct LFFDRunner : public GGMLRunner {
    std::unique_ptr<LFFDModel> model;

    static bool detect(const String2TensorStorage& tensors) {
        return tensors.find("lffd.conv20_3_bbox.weight") != tensors.end();
    }

    LFFDRunner(ggml_backend_t backend, const String2TensorStorage& tensors, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager), model(std::make_unique<LFFDModel>()) {
        model->init(params_ctx, tensors, "");
    }

    std::string get_desc() override {
        return "lffd";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        model->get_param_tensors(tensors);
    }

    sd::Tensor<float> compute(int n_threads, const sd::Tensor<float>& input) {
        auto get_graph = [&]() {
            ggml_cgraph* graph = new_graph_custom(1 << 12);
            auto x             = make_input(input);
            auto runner_ctx    = get_context();
            ggml_build_forward_expand(graph, model->forward(&runner_ctx, x));
            return graph;
        };
        return take_or_empty(GGMLRunner::compute(get_graph, n_threads, false));
    }
};

#endif  // __SD_MODEL_DETECTOR_LFFD_H__
