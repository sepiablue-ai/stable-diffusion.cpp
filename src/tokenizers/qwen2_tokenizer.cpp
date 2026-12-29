#include "qwen2_tokenizer.h"

#include "core/util.h"
#include "vocab/vocab.h"

void Qwen2Tokenizer::load_from_merges(const std::string& merges_utf8_str) {
    auto byte_unicode_pairs = bytes_to_unicode();
    byte_encoder            = std::map<int, std::u32string>(byte_unicode_pairs.begin(), byte_unicode_pairs.end());
    for (auto& pair : byte_unicode_pairs) {
        byte_decoder[pair.second] = pair.first;
    }

    std::vector<std::u32string> bytes, specials;
    for (const auto& pair : byte_unicode_pairs) {
        bytes.push_back(pair.second);
    }
    for (auto& special_token : special_tokens) {
        specials.push_back(utf8_to_utf32(special_token));
    }
    table.build(bytes, merges_utf8_str, specials);
    encoder_len = table.tokens();
    bpe_len     = table.merges();
    LOG_DEBUG("vocab size: %d, merges size %d", encoder_len, bpe_len);
}

static const std::vector<std::string>& qwen2_special_tokens() {
    static const std::vector<std::string> tokens = {
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|quad_start|>",
        "<|quad_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<tool_call>",
        "</tool_call>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|fim_pad|>",
        "<|repo_name|>",
        "<|file_sep|>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
        "<|boi_token|>",
        "<|bor_token|>",
        "<|eor_token|>",
        "<|bot_token|>",
        "<|tms_token|>",
    };
    return tokens;
}

Qwen2Tokenizer::Qwen2Tokenizer(const std::string& merges_utf8_str)
    : Qwen2Tokenizer(merges_utf8_str, qwen2_special_tokens()) {
}

Qwen2Tokenizer::Qwen2Tokenizer(const std::string& merges_utf8_str,
                               const std::vector<std::string>& special_tokens_override)
    : BPETokenizer(R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)") {
    UNK_TOKEN = "<|endoftext|>";
    EOS_TOKEN = "<|endoftext|>";
    PAD_TOKEN = "<|endoftext|>";

    UNK_TOKEN_ID = 151643;
    EOS_TOKEN_ID = 151643;
    PAD_TOKEN_ID = 151643;

    special_tokens = special_tokens_override;

    if (merges_utf8_str.size() > 0) {
        load_from_merges(merges_utf8_str);
    } else {
        load_from_merges(load_qwen2_merges());
    }
}
