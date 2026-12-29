# stable-diffusion.cpp with SnapRef for Anima

This is a fork of [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) at
`master-1239-786ac39`, with [SnapRef](https://github.com/ArcAnima/SnapRef) for Anima added (draw the character of a
reference picture without a LoRA), and changes that make Anima need less memory and time on a CPU. It is used by [anima-cpu](https://github.com/sepiablue-ai/anima-cpu).
Unofficial; not affiliated with stable-diffusion.cpp, SnapRef or CircleStone Labs.

## Use

```sh
sd-cli --diffusion-model anima-q4.gguf --llm qwen3-q4.gguf --vae vae.safetensors --taesd taew.safetensors \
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

Write only the scene in the prompt. Without `-r` and `--snapref`, sd-cli works as upstream
`master-1239-786ac39`. The release zip is built with `GGML_LLAMAFILE=ON`, which upstream's is not: the rounding order
differs, so its images differ very slightly from upstream's.

| Environment variable | Meaning |
|---|---|
| `SD_SNAPREF_CACHE=DIR` | save what is read from a reference picture in DIR (an existing directory, about 220 MB per picture) and reuse it; nothing in sd-cli deletes these files |
| `SD_ANIMA_LOWMEM=0` | turn the low-memory sampling off |
| `SD_ANIMA_RAM_MB=N` | memory for the weights while sampling (default: available memory − 300 MB) |
| `SD_ANIMA_TRIM_TEXT=0` | keep the zero rows that pad the text (they are left out otherwise; the rounding differs very slightly) |
| `SD_TAE_BAND_MB=N` | size of the largest buffer when the tiny video VAE decodes in bands on a CPU (default 64, or 256 with AVX-512, where the convolutions do not need that buffer; 0: no bands; the image is the same) |
| `SD_FA_BF16=0` | turn off the AVX-512 BF16 flash-attention path (default on when the CPU supports AVX-512 BF16) |
| `SD_FAST_BLOCK=0`, `SD_FAST_CONV=0`, `SD_FAST_MATMUL=0` | turn off the fast AVX-512 kernels for the transformer blocks, the convolutions and the matrix products (default on when the CPU supports them; the image is the same) |

## What was changed

- `src/model/diffusion/anima_snapref.hpp` (new) reads the adapter; `anima.hpp` runs the reference pass (reference
  LoRA, mode embedding, t = 0, the empty caption, RoPE at t = ref_t centred on the target) and keeps the self-attention
  K/V of every block, then lets the target read them with the target LoRA on.
- The image pipeline (`generation_image.cpp`, `image_edit.dgl`, `image_reference.dgl`) shrinks the reference with
  antialiased lanczos on the 8-bit picture and encodes it with the VAE mean, as the ComfyUI node does, and encodes the
  empty caption; options are plumbed through `config`, `options.cpp`, the predictor bindings and `dit.cpp`.
- `SD_SNAPREF_DUMP=<dir>` writes the reference latent and some K/V as float32 files (for checking against ComfyUI).
- Low memory: `anima_lowmem.hpp` (new) and `anima.hpp` compute what is needed once first, release those weights, and
  stream the blocks that do not fit in memory from the disk. `execution_engine.cpp` gives freed memory back to the system.
- Speed: `tae.hpp` skips the frames the tiny VAE would throw away, `modulate.cpp` uses SIMD, and `anima_snapref.hpp` /
  `anima.hpp` save and reuse the reference K/V.
- ggml: flash attention packs K/V once (`ops.cpp`, `simd-gemm.h`, `patches/ggml_attention.patch`), plus CPU optimizations
  in `patches/ggml_cpu_opt.patch` (sequential tiled `im2col`, AVX-512/AVX2 `quantize_row_q8_K`, AVX-512 BF16 flash attention,
  and hoisted SoftMax reduction). ggml is a submodule, so these patches of anima-cpu are not in this repository.
- Fast engine, by [robustonian](https://github.com/robustonian): on CPUs with AVX-512, whole parts of the model (attention,
  feed-forward, convolutions) are computed as one operation, with every rounding of the code they replace, so that no pixel
  changes. `src/core/cpu/dit_block.cpp` and `conv_block.cpp` recognize them; the kernels are in `patches/fast_ggml.patch`.
  Also a flat table for the tokenizers, PNG written on all threads, and shorter waits while loading.
- To build, apply `ggml_attention.patch`, `ggml_cpu_opt.patch` and `fast_ggml.patch` of anima-cpu inside `ggml`, in that order.

Checked against the SnapRef ComfyUI node (anima-base v1.0, same seed and settings): the images differ as little as
upstream sd.cpp and ComfyUI differ without SnapRef (PSNR 35.1 dB vs 34.6 dB).

## Licenses

- stable-diffusion.cpp and ggml: MIT (`LICENSE` and `ggml/LICENSE`; in the release zip `LICENSE` and `ggml.txt`).
- The SnapRef code in `anima_snapref.hpp` / `anima.hpp` is ported from ArcAnima/SnapRef, Apache License 2.0
  (`LICENSE-SnapRef`); the changes are listed at the top of `anima_snapref.hpp`.
- The SnapRef weights and Anima are not included; they are under the CircleStone Labs Non-Commercial License.
