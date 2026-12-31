#ifndef __SD_API_GENERATION_FAST_H__
#define __SD_API_GENERATION_FAST_H__

#include <string>
#include <vector>

#include "api/generation.h"

namespace sd::api {
    struct FastModeResult {
        ImageConfig image;
        std::string steppe_model_path;
        std::string unused_reason;  // why normal mode is used instead, empty in fast mode
        std::vector<float> fallback_sigmas;
        std::string face_detector_path;
        double face_max_area_ratio = 0.0;
        int face_target_width      = 0;
        int face_target_height     = 0;
    };

    FastModeResult resolve_fast_mode(const GenerationContext& context,
                                     const ModelDefinition& definition,
                                     const ImageConfig& raw_image);
}

#endif  // __SD_API_GENERATION_FAST_H__
