# ComfyUI-INT8-CLIP-SM75

[English](README.md) · **Русский**

**Опциональная нода-ускоритель (`INT8 CLIP Fast (SM75)`) для ConvRot256 INT8 текстовых энкодеров в ComfyUI на NVIDIA Turing (SM75).**

На архитектуре Turing (SM75, RTX 20-серия) нет аппаратного BF16, поэтому ComfyUI запускает текстовые энкодеры в FP32. Профилирование `qwen3vl_4b-INT8-ConvRot-from-BF16` показывает, что **75.1%** времени уходит в обычный FP32 SGEMM без Tensor Cores (`volta_sgemm`), **15.8%** - в FP32 attention и **3.8%** - в деквантизацию всех 252 INT8-матриц в FP32 на каждом промпте.

Нода ускоряет подключённую ветку CLIP в **2.5x - 3.4x**, не затрагивая стоковый ComfyUI и неподключённые ветки:
- **FP16 Tensor Core W8A16**: активации и memory-efficient attention выполняются в FP16 с косинусным сходством `0.99994 - 1.00000` относительно стокового FP32.
- **Regular Hadamard H256 на стороне активаций**: вместо обратного H256 по 3.65 GB весов вращается крошечный тензор активаций `[M, K]` (с кэшированием между `q/k/v` и `gate/up`).
- **Fused SM75 W8A16 WMMA Tensor Core GEMM** (`M <= wmma_max_tokens`, по умолчанию `96`): деквантизация `int8 -> fp16` прямо в регистрах (трюк с FP16-экспонентой `0x6400`), `w_scale` в FP32-эпилоге - без записи/чтения 7.3 GB FP16 весов в VRAM.
- **Потоковый деквант INT8 -> FP16 + cuBLAS FP16 TC** (`M > wmma_max_tokens`): без Hadamard по весам и с быстрыми `256x128` Tensor Core тайлами на длинных промптах.
- **Ноль лишней постоянной VRAM**: временный FP16 scratch-буфер освобождается сразу после завершения кодирования промпта.

[Установка](#установка) · [Использование](#использование) · [Бенчмарки](#бенчмарки) · [Настройки](#настройки) · [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/README.ru.md) · [ComfyUI-Krea2-Fast-SM75](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75/blob/main/README.ru.md) · [Релизы Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)

## Установка

Склонируйте репозиторий в `ComfyUI/custom_nodes/` (или через **ComfyUI Manager -> Install via Git URL**):

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75.git
```

### Сборка CUDA-библиотеки SM75 W8A16

Режим `fp16_only` работает из коробки без компиляции. Для включения fused SM75 W8A16 WMMA и H256 на активациях (`mode = w8a16_sm75`) соберите `cuda/w8a16_sm75.cu` (нужен CUDA Toolkit `nvcc`; на Windows запускайте из x64 Visual Studio Developer PowerShell с `cl.exe` в `PATH`; CUTLASS и заголовки PyTorch C++ не требуются):

```powershell
cd ComfyUI-INT8-CLIP-SM75
python build.py
```

Сборка создаст `w8a16_sm75.dll` (Windows) или `libw8a16_sm75.so` (Linux). Проверить окружение без сборки можно командой `python install.py --check`.

## Использование

Поставьте **INT8 CLIP Fast (SM75)** (категория `conditioning/sm75`) между `Load CLIP` (`CLIPLoader`) и загрузчиками LoRA / `CLIPTextEncode`:

```text
CLIPLoader -> INT8 CLIP Fast (SM75) -> [опционально LoRA] -> CLIPTextEncode
```

Поддерживает стандартный байпас `Ctrl+B`, проброс через `clip.clone()` в LoRA-загрузчиках и ComfyUI `DynamicVRAM` (`comfy-aimdo 0.6.2` / `comfy-kitchen 0.2.45`). На GPU не-SM75 и на моделях без ConvRot256 INT8 работает как безопасный pass-through.

Готовый эталонный граф Krea 2 SM75 с этой нодой и `Krea2 Fast (SM75)` доступен в [ComfyUI-Krea2-Fast-SM75/workflows/Krea2_SM75_Master.json](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75/blob/main/workflows/Krea2_SM75_Master.json).

## Конвертация своего INT8 ConvRot энкодера

> **Веса моделей в репозитории не распространяются.** Скачайте исходный текстовый/VL энкодер Qwen3-VL-4B (BF16 или `qwen3vl_4b_fp8_scaled`) из официального источника и конвертируйте локально через портативный **[Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)** (скачайте `Strata-Forge-*-win64.zip` из Releases, например [`strata-forge-v0.1.0`](https://github.com/Lotargo/sm75-llm-lab/releases/tag/strata-forge-v0.1.0) - клонировать весь репозиторий не нужно; **Strata Studio** относится к движку Strata для LLM и здесь не требуется):

- **GUI:** распакуйте `Strata-Forge-*-win64.zip`, запустите `Strata Forge.exe`, перетащите файл `qwen3vl_4b` `.safetensors` в окно, выберите **`INT8 ConvRot`** и нажмите **Конвертировать**.
- **CLI:** из распакованной папки `Strata Forge` (сам подхватит локальный Python / ComfyUI с `torch` и `safetensors`):

```powershell
.\strata-forge.exe "path\to\qwen3vl_4b_bf16_or_fp8_scaled.safetensors" "qwen3vl_4b-INT8-ConvRot.safetensors" --safetensors-format int8_convrot --device auto
```

*(На Linux или из исходников используйте `python -m gguf_forge.cli` из [sm75-llm-lab/dense_converter](https://github.com/Lotargo/sm75-llm-lab/blob/main/dense_converter/README.ru.md).)*

Положите полученный файл в `ComfyUI/models/text_encoders/` и выберите его в `Load CLIP` (`type = krea2`).

## Бенчмарки

Замеры на **RTX 2070 Super Mobile (8 GiB, SM75)**, PyTorch `2.13.0+cu130`, `comfy-kitchen 0.2.42`, `qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors` (`CLIPType.KREA2`):

| Длина промпта | Стоковый FP32 | `INT8 CLIP Fast (SM75)` | Ускорение | Rel L2 | Cosine sim |
|---|---:|---:|---:|---:|---:|
| Короткий (`31 tok`) | `263.1 ms` | **`104.6 ms`** | **2.52x** | `0.12%` | **`1.00000`** |
| Средний (`111 tok`) | `407.6 ms` | **`159.6 ms`** | **2.55x** | `0.32%` | **`1.00000`** |
| Средний (`271 tok`) | `563.4 ms` | **`185.8 ms`** | **3.03x** | `1.58%` | **`0.99996`** |
| Длинный (`1104 tok`) | `1860.9 ms` | **`553.6 ms`** | **3.36x** | `1.16%` | **`0.99994`** |

Мультимодальное кодирование с изображением (Qwen3-VL-4B с vision-токенами, например `Krea2EditGroundedEncode` на `768 px`, медиана тёплого прогона end-to-end включая vision tower): **`1.647 s -> 0.835 s` (ускорение 1.97x)** при `37.43 dB` PSNR (`1.86` MAE/255) на контрольном 12-шаговом edit-рендере.

Непатченные ветки CLIP на тех же загруженных весах остаются **побитово идентичными** стоку (`torch.equal == True`).

## Настройки

- `mode`:
  - `w8a16_sm75` (по умолчанию): FP16 TC + H256 на активациях + fused SM75 W8A16 WMMA (`M <= wmma_max_tokens`) / потоковый деквант + cuBLAS FP16 TC (`M > wmma_max_tokens`).
  - `fp16_only`: чистый FP16 Tensor Core без кастомной CUDA-библиотеки (резервный вариант, если `w8a16_sm75.dll` / `.so` не собрана).
  - `off`: отключить ускорение.
- `wmma_max_tokens` (по умолчанию `96`): порог числа токенов, ниже которого используется fused W8A16 WMMA ядро вместо потокового декванта + cuBLAS.

## Защитные откаты

- Автоматически пропускает модели без `TensorWiseINT8Layout (convrot=True, convrot_groupsize=256)`, слои с LoRA-хуками (`weight_function`, `bias_function`, `pre_quant_scale`), веса на CPU и GPU не-SM75.
- Хуки активируются строго через `ContextVar` на время вызова `encode_from_tokens` клонированного CLIP.

## Лицензия

Apache License 2.0. Подробнее в [LICENSE](LICENSE).
