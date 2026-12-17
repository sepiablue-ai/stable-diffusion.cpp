# stable-diffusion.cpp with SnapRef for Anima

This is a fork of [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) at
`master-1239-786ac39`, with [SnapRef](https://github.com/ArcAnima/SnapRef) for Anima added: draw the character of a
reference picture without a LoRA. It is used by [anima-cpu](https://github.com/sepiablue-ai/anima-cpu).
Unofficial; not affiliated with stable-diffusion.cpp, SnapRef or CircleStone Labs.

## Use

```sh
sd-cli --diffusion-model anima-q3.gguf --llm qwen3-q4.gguf --vae vae.safetensors --taesd taew.safetensors \
  -p "masterpiece, best quality, 1girl, solo, upper body, sitting at a cafe table" \
  -r character.png --snapref snapref_v3.safetensors -o out.png
```

| Option | Meaning |
|---|---|
| `--snapref FILE` | SnapRef adapter (`snapref_v3.safetensors`, bf16, from [0ppxnhximxr/snapref-v3](https://huggingface.co/0ppxnhximxr/snapref-v3)); the pictures are the `-r` images |
| `--snapref-strength X` | how much the picture counts, 0 to 2 (default 1, as trained) |
| `--snapref-mode cs\|char` | character and style (default), or the character only |
| `--snapref-mp X` | the picture is shrunk to X megapixels (default 0.25; the ComfyUI node uses 1.0) |
| `--snapref-lora-type T` | adapter LoRAs in memory: `q8_0` (default), `f16`, `bf16`, `f32` |

Write only the scene in the prompt. Without `-r` and `--snapref`, sd-cli works and draws exactly as upstream
`master-1239-786ac39` (identical pixels, with and without a LoRA).

## What was changed

- `src/model/diffusion/anima_snapref.hpp` (new) reads the adapter; `anima.hpp` runs the reference pass (reference
  LoRA, mode embedding, t = 0, the empty caption, RoPE at t = ref_t centred on the target) and keeps the self-attention
  K/V of every block, then lets the target read them with the target LoRA on.
- The image pipeline (`generation_image.cpp`, `image_edit.dgl`, `image_reference.dgl`) shrinks the reference with
  antialiased lanczos on the 8-bit picture and encodes it with the VAE mean, as the ComfyUI node does, and encodes the
  empty caption; options are plumbed through `config`, `options.cpp`, the predictor bindings and `dit.cpp`.
- `SD_SNAPREF_DUMP=<dir>` writes the reference latent and some K/V as float32 files (for checking against ComfyUI).

Checked against the SnapRef ComfyUI node (anima-base v1.0, same seed and settings): the images differ as little as
upstream sd.cpp and ComfyUI differ without SnapRef (PSNR 35.1 dB vs 34.6 dB).

## Licenses

- stable-diffusion.cpp and ggml: MIT ([LICENSE](LICENSE), [ggml/LICENSE](ggml/LICENSE)).
- The SnapRef code in `anima_snapref.hpp` / `anima.hpp` is ported from ArcAnima/SnapRef, Apache License 2.0
  ([LICENSE-SnapRef](LICENSE-SnapRef)); the changes are listed at the top of `anima_snapref.hpp`.
- The SnapRef weights and Anima are not included; they are under the CircleStone Labs Non-Commercial License.
