# ComfyUI-INT8-CLIP-SM75

**English** · [Русский](README.ru.md)

**Opt-in per-CLIP SM75 W8A16 FP16 Tensor Core accelerator (`INT8 CLIP Fast (SM75)`) for ConvRot256 INT8 text encoders in ComfyUI.**

On NVIDIA Turing (SM75, RTX 20-series), BF16 is unavailable so ComfyUI runs text encoders in FP32 by default. Profiling `qwen3vl_4b-INT8-ConvRot-from-BF16` shows **75.1%** of encoding time spent in non-Tensor-Core FP32 SGEMM (`volta_sgemm`), **15.8%** in FP32 attention, and **3.8%** dequantizing all 252 INT8 weights to FP32 on every prompt.

This node accelerates the cloned CLIP branch by **2.5x - 3.4x** while keeping stock ComfyUI and unpatched CLIP branches bit-exact untouched:
- **FP16 Tensor Core W8A16 execution**: runs activations and memory-efficient attention in FP16 with `0.99994 - 1.00000` cosine similarity vs stock FP32.
- **Activation-side Regular Hadamard H256**: rotates the tiny `[M, K]` activation tensor instead of applying inverse H256 to 3.65 GB of weights, and shares rotated activations across sibling projections (`q/k/v` and `gate/up`).
- **Fused SM75 W8A16 WMMA Tensor Core GEMM** (`M <= wmma_max_tokens`, default `96`): dequantizes `int8 -> fp16` in registers on the fly via the `0x6400` FP16 bias trick with per-channel `w_scale` in the FP32 epilogue, eliminating 7.3 GB of FP16 weight writes/reads in VRAM.
- **Streaming INT8 -> FP16 weight dequantization + cuBLAS FP16 TC** (`M > wmma_max_tokens`): avoids weight-side Hadamard rotation while exploiting `256x128` Turing Tensor Core tiles on long prompts.
- **Zero persistent VRAM overhead**: temporary FP16 scratch buffers are released immediately when encoding finishes so downstream diffusion models get full VRAM.

[Install](#install) · [Usage](#usage) · [Benchmarks](#benchmarks) · [Controls](#controls) · [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) · [ComfyUI-Krea2-Fast-SM75](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75) · [Strata Forge Releases](https://github.com/Lotargo/sm75-llm-lab/releases)

## Install

Clone into `ComfyUI/custom_nodes/` (or install via **ComfyUI Manager -> Install via Git URL**):

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75.git
```

### Build the SM75 W8A16 CUDA library

The pure FP16 path (`mode = fp16_only`) works out of the box without compilation. To enable the fused SM75 W8A16 WMMA + activation-side H256 kernels (`mode = w8a16_sm75`), compile `cuda/w8a16_sm75.cu` (requires CUDA Toolkit `nvcc`; on Windows, run from an x64 Visual Studio Developer PowerShell with `cl.exe` on `PATH`; no CUTLASS or PyTorch C++ headers needed):

```powershell
cd ComfyUI-INT8-CLIP-SM75
python build.py
```

This writes `w8a16_sm75.dll` on Windows or `libw8a16_sm75.so` on Linux. Check prerequisites without building via `python install.py --check`.

## Usage

Place **INT8 CLIP Fast (SM75)** (category `conditioning/sm75`) between `Load CLIP` (`CLIPLoader`) and downstream LoRA loaders / `CLIPTextEncode`:

```text
CLIPLoader -> INT8 CLIP Fast (SM75) -> [optional LoRA loaders] -> CLIPTextEncode
```

Supports standard `Ctrl+B` bypass, downstream `clip.clone()` propagation through LoRA loaders, and ComfyUI `DynamicVRAM` (`comfy-aimdo 0.6.2` / `comfy-kitchen 0.2.45`). Safe no-op on non-SM75 GPUs or non-ConvRot256-INT8 encoders.

A ready-to-import full Krea 2 SM75 workflow using this node alongside `Krea2 Fast (SM75)` is available at [ComfyUI-Krea2-Fast-SM75/workflows/Krea2_SM75_Master.json](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75/blob/main/workflows/Krea2_SM75_Master.json).

## Preparing your own INT8 ConvRot text encoder

> **No model weights are distributed in this repository.** Download the source Qwen3-VL-4B text/VL encoder from its original release (BF16 or `qwen3vl_4b_fp8_scaled`) and convert it locally using **[Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)** (download the portable `Strata-Forge-*-win64.zip` from Releases, e.g. [`strata-forge-v0.1.0`](https://github.com/Lotargo/sm75-llm-lab/releases/tag/strata-forge-v0.1.0) - no need to clone the full repo; **Strata Studio** is for Strata LLM serving and is not needed here):

- **GUI:** extract `Strata-Forge-*-win64.zip`, launch `Strata Forge.exe`, drop your `qwen3vl_4b` `.safetensors` file onto the window, pick **`INT8 ConvRot`**, and click **Convert**.
- **CLI:** from the extracted `Strata Forge` folder (automatically uses your local ComfyUI/Python `torch` + `safetensors`):

```powershell
.\strata-forge.exe "path\to\qwen3vl_4b_bf16_or_fp8_scaled.safetensors" "qwen3vl_4b-INT8-ConvRot.safetensors" --safetensors-format int8_convrot --device auto
```

*(On Linux or from source, use `python -m gguf_forge.cli` from [sm75-llm-lab/dense_converter](https://github.com/Lotargo/sm75-llm-lab/tree/main/dense_converter).)*

Place the converted file into `ComfyUI/models/text_encoders/` and select it in `Load CLIP` (`type = krea2`).

## Benchmarks

Measured on **RTX 2070 Super Mobile (8 GiB, SM75)**, PyTorch `2.13.0+cu130`, `comfy-kitchen 0.2.42`, `qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors` (`CLIPType.KREA2`):

| Prompt length | Stock FP32 | `INT8 CLIP Fast (SM75)` | Speedup | Rel L2 | Cosine sim |
|---|---:|---:|---:|---:|---:|
| Short (`31 tok`) | `263.1 ms` | **`104.6 ms`** | **2.52x** | `0.12%` | **`1.00000`** |
| Medium (`111 tok`) | `407.6 ms` | **`159.6 ms`** | **2.55x** | `0.32%` | **`1.00000`** |
| Medium (`271 tok`) | `563.4 ms` | **`185.8 ms`** | **3.03x** | `1.58%` | **`0.99996`** |
| Long (`1104 tok`) | `1860.9 ms` | **`553.6 ms`** | **3.36x** | `1.16%` | **`0.99994`** |

Multimodal image-grounded encoding (Qwen3-VL-4B with vision tokens, e.g. `Krea2EditGroundedEncode` at `768 px`, end-to-end warm median including vision tower): **`1.647 s -> 0.835 s` (1.97x speedup)**, keeping `37.43 dB` PSNR (`1.86` MAE/255) on matched 12-step edit renders.

Unpatched CLIP branches sharing the same loaded weights remain **100% bit-exact** (`torch.equal == True`).

## Controls

- `mode`:
  - `w8a16_sm75` (default): FP16 TC + activation-side H256 + fused SM75 W8A16 WMMA (`M <= wmma_max_tokens`) / streaming dequant + cuBLAS FP16 TC (`M > wmma_max_tokens`).
  - `fp16_only`: pure FP16 Tensor Core path without custom CUDA library (fallback if `w8a16_sm75.dll` / `.so` is not built).
  - `off`: pass through untouched.
- `wmma_max_tokens` (default `96`): token count threshold below which the fused in-register W8A16 WMMA kernel runs instead of streaming dequant + cuBLAS FP16 GEMM.

## Safety fallbacks

- Automatically passes through untouched when no `TensorWiseINT8Layout (convrot=True, convrot_groupsize=256)` layers are present, when LoRA/weight hooks (`weight_function`, `bias_function`, `pre_quant_scale`) are attached, when weights are offloaded to CPU, or on non-SM75 GPUs.
- ContextVar-gated per encode call so unpatched CLIP branches and bypassed nodes execute stock ComfyUI unmodified.

## License

Apache License 2.0. See [LICENSE](LICENSE).
