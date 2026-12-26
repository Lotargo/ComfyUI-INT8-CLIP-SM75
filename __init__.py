"""Optional per-CLIP accelerator node for ConvRot256 INT8 text encoders on NVIDIA Turing (SM75).

ComfyUI runs text encoders in FP32 on SM75 (because BF16 is unavailable on Turing),
causing 75%+ of encoding time to execute in non-Tensor-Core FP32 SGEMM and ~16% in
FP32 attention. This node switches the cloned CLIP branch to FP16 Tensor Core W8A16:
- FP16 activations + FP16 memory-efficient attention
- Regular H256 rotation on the small activation tensor (shared across sibling projections)
- Fused SM75 W8A16 WMMA Tensor Core GEMM for short prompts (M <= wmma_max_tokens, zero
  FP16 weight materialization in VRAM)
- Streaming int8 -> fp16 weight dequantization + cuBLAS FP16 Tensor Cores for longer prompts

Leaves stock ComfyUI and unpatched CLIP branches untouched. Supports Ctrl+B bypass.
"""
from __future__ import annotations

from contextvars import ContextVar
import functools
import importlib.util
import logging
import os
from pathlib import Path

import torch

log = logging.getLogger("INT8Clip.SM75")
_ACTIVE_STATE_VAR: ContextVar[dict | None] = ContextVar("int8_clip_sm75_state", default=None)
_OPS = None
_OPS_TRIED = False


def _try_load_ops():
    global _OPS, _OPS_TRIED
    if _OPS_TRIED:
        return _OPS
    _OPS_TRIED = True
    here = Path(__file__).resolve().parent
    lib_name = "w8a16_sm75.dll" if os.name == "nt" else "libw8a16_sm75.so"
    if (here / lib_name).is_file() and (here / "w8a16_ops.py").is_file():
        try:
            spec = importlib.util.spec_from_file_location("_int8_clip_sm75_ops", here / "w8a16_ops.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _OPS = mod
        except Exception as err:
            log.warning("[INT8-CLIP-SM75] could not load bundled w8a16_ops: %s", err)
    else:
        log.info("[INT8-CLIP-SM75] %s not built yet; fp16_only path remains available", lib_name)
    return _OPS


def _is_convrot256_int8_weight(weight) -> bool:
    params = getattr(weight, "_params", None)
    return (
        params is not None
        and getattr(weight, "_layout_cls", None) == "TensorWiseINT8Layout"
        and getattr(params, "convrot", False)
        and getattr(params, "convrot_groupsize", 0) == 256
        and getattr(params, "is_weight", False)
        and not getattr(params, "transposed", False)
        and not getattr(params, "tiled", False)
    )


def _iter_inner_models(cond_stage_model):
    """Find underlying transformer backbone(s) inside a ComfyUI CLIP cond_stage_model."""
    seen = set()
    for mod in cond_stage_model.modules():
        if id(mod) in seen:
            continue
        if hasattr(mod, "embed_tokens") and hasattr(mod, "layers"):
            seen.add(id(mod))
            yield mod


def _instrument_backbone(inner) -> int:
    """Attach ContextVar-gated hooks once per backbone (zero effect when node is inactive)."""
    if getattr(inner, "_int8_clip_sm75_instrumented", False):
        return getattr(inner, "_int8_clip_sm75_wrapped_count", 0)

    # 1. Embed output cast to FP16 when active
    orig_embed_fwd = inner.embed_tokens.forward

    @functools.wraps(orig_embed_fwd)
    def gated_embed_fwd(*args, **kwargs):
        out = orig_embed_fwd(*args, **kwargs)
        st = _ACTIVE_STATE_VAR.get()
        if st is not None and out.is_cuda and out.dtype != torch.float16:
            return out.to(torch.float16)
        return out

    inner.embed_tokens.forward = gated_embed_fwd

    # 1b. Multimodal embeds (text + vision tokens) arrive pre-built in FP32 from sd1_clip;
    # cast them to FP16 at backbone entry when active so INT8 layers use FP16 Tensor Cores.
    orig_inner_fwd = inner.forward

    @functools.wraps(orig_inner_fwd)
    def gated_inner_fwd(*args, **kwargs):
        st = _ACTIVE_STATE_VAR.get()
        if st is not None:
            embeds = kwargs.get("embeds")
            if embeds is not None and embeds.is_cuda and embeds.dtype != torch.float16:
                kwargs = dict(kwargs)
                kwargs["embeds"] = embeds.to(torch.float16)
            elif len(args) >= 3 and isinstance(args[2], torch.Tensor):
                emb = args[2]
                if emb.is_cuda and emb.dtype != torch.float16:
                    args = (*args[:2], emb.to(torch.float16), *args[3:])
        return orig_inner_fwd(*args, **kwargs)

    inner.forward = gated_inner_fwd

    # 2. Wrap ConvRot256 INT8 linear projections
    wrapped = 0
    for mod in inner.modules():
        w = getattr(mod, "weight", None)
        if not _is_convrot256_int8_weight(w):
            continue
        if getattr(mod.forward, "_int8_clip_sm75_linear", False):
            continue
        orig_fwd = mod.forward

        def _make_linear(m_ref, of):
            @functools.wraps(of)
            def fast_linear(x):
                st = _ACTIVE_STATE_VAR.get()
                if st is None or st["mode"] != "w8a16_sm75" or _OPS is None:
                    return of(x)
                if (
                    m_ref.training
                    or getattr(m_ref, "weight_function", ())
                    or getattr(m_ref, "bias_function", ())
                    or getattr(m_ref, "pre_quant_scale", None) is not None
                    or not x.is_cuda
                    or x.dtype != torch.float16
                ):
                    return of(x)
                wt = m_ref.weight
                if not _is_convrot256_int8_weight(wt):
                    return of(x)

                def _run_on_gpu_weight(wt_gpu, bias_gpu):
                    if not _is_convrot256_int8_weight(wt_gpu):
                        return None
                    qdata = getattr(wt_gpu, "_qdata", None)
                    wscale = getattr(wt_gpu._params, "scale", None)
                    if (
                        qdata is None
                        or wscale is None
                        or not qdata.is_cuda
                        or not wscale.is_cuda
                        or qdata.dtype != torch.int8
                        or not qdata.is_contiguous()
                    ):
                        return None
                    orig_shape = x.shape
                    k = orig_shape[-1]
                    n = qdata.shape[0]
                    if k != qdata.shape[1] or (k & 255) != 0:
                        return None
                    m = x.numel() // k
                    if m <= 0:
                        return None
                    x2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(m, k).contiguous()
                    if not _OPS.eligible(x2d):
                        return None

                    # Shared H256(X) rotation cache (retains x_ref so allocator cannot alias ptr)
                    if (
                        st["rot_x_ref"] is not None
                        and st["rot_x_ref"].data_ptr() == x2d.data_ptr()
                        and st["rot_x_ref"].shape == x2d.shape
                        and st["rot_x_ref"].device == x2d.device
                    ):
                        xrot = st["rot_x_out"]
                        st["rot_hits"] += 1
                    else:
                        xrot = _OPS.rotate_h256_fp16(x2d)
                        st["rot_x_ref"] = x2d
                        st["rot_x_out"] = xrot
                        st["rot_calls"] += 1

                    bias_fp16 = None
                    if bias_gpu is not None:
                        if not bias_gpu.is_cuda:
                            return None
                        bias_fp16 = (
                            bias_gpu
                            if (bias_gpu.dtype == torch.float16 and bias_gpu.is_contiguous())
                            else bias_gpu.to(torch.float16).contiguous()
                        )

                    if m <= st["wmma_max_tokens"] and (n & 63) == 0:
                        out = _OPS.wmma_gemm(xrot, qdata, wscale, bias_fp16)
                        st["wmma_calls"] += 1
                    else:
                        if st["scratch"] is None or st["scratch"].numel() < n * k or st["scratch"].device != x.device:
                            st["scratch"] = torch.empty(n * k, device=x.device, dtype=torch.float16)
                        w_fp16 = _OPS.dequant_int8_fp16(qdata, wscale, st["scratch"])
                        out = torch.nn.functional.linear(xrot, w_fp16, bias_fp16)
                        st["dequant_calls"] += 1
                    return out if len(orig_shape) == 2 else out.reshape(*orig_shape[:-1], n)

                qdata0 = getattr(wt, "_qdata", None)
                if qdata0 is not None and qdata0.is_cuda:
                    res = _run_on_gpu_weight(wt, m_ref.bias)
                    return res if res is not None else of(x)

                # DynamicVRAM / lowvram path: pin QuantizedTensor on GPU without eager FP32/FP16 dequant
                try:
                    from comfy.ops import CastBiasWeightContext
                except Exception:
                    return of(x)
                old_fcw = getattr(m_ref, "comfy_force_cast_weights", False)
                old_fpm = getattr(m_ref, "_full_precision_mm", False)
                m_ref.comfy_force_cast_weights = False
                m_ref._full_precision_mm = False
                try:
                    with CastBiasWeightContext(
                        m_ref,
                        input=None,
                        dtype=wt.dtype,
                        device=x.device,
                        bias_dtype=x.dtype,
                        offloadable=True,
                    ) as (wt_gpu, bias_gpu):
                        res = _run_on_gpu_weight(wt_gpu, bias_gpu)
                        if res is not None:
                            return res
                finally:
                    m_ref.comfy_force_cast_weights = old_fcw
                    m_ref._full_precision_mm = old_fpm
                return of(x)

            fast_linear._int8_clip_sm75_linear = True
            return fast_linear

        mod.forward = _make_linear(mod, orig_fwd)
        wrapped += 1

    # 3. Clear per-subblock rotation cache around self_attn / mlp to avoid stale refs
    for layer in inner.layers:
        for attr in ("self_attn", "mlp"):
            subm = getattr(layer, attr, None)
            if subm is None or getattr(subm.forward, "_int8_clip_sm75_scope", False):
                continue
            orig_sub = subm.forward

            def _make_scope(of):
                @functools.wraps(of)
                def scoped_fwd(*args, **kwargs):
                    st = _ACTIVE_STATE_VAR.get()
                    if st is None:
                        return of(*args, **kwargs)
                    st["rot_x_ref"] = None
                    st["rot_x_out"] = None
                    try:
                        return of(*args, **kwargs)
                    finally:
                        st["rot_x_ref"] = None
                        st["rot_x_out"] = None

                scoped_fwd._int8_clip_sm75_scope = True
                return scoped_fwd

            subm.forward = _make_scope(orig_sub)

    inner._int8_clip_sm75_instrumented = True
    inner._int8_clip_sm75_wrapped_count = wrapped
    return wrapped


class INT8ClipFastSM75:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "mode": (["w8a16_sm75", "fp16_only", "off"], {"default": "w8a16_sm75"}),
                "wmma_max_tokens": ("INT", {"default": 96, "min": 0, "max": 256, "step": 16}),
            }
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "patch"
    CATEGORY = "conditioning/sm75"
    DESCRIPTION = (
        "Accelerates ConvRot256 INT8 text encoders (e.g. Qwen3-VL-4B INT8) on NVIDIA Turing (SM75) "
        "by 2.5x-3.5x using FP16 Tensor Core W8A16 WMMA and activation-side H256 rotation. "
        "Safe no-op on non-INT8 or non-SM75 setups; supports Ctrl+B bypass."
    )

    def patch(self, clip, mode="w8a16_sm75", wmma_max_tokens=96):
        if mode == "off" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
            return (clip,)

        ops = _try_load_ops()
        effective_mode = mode if (mode == "fp16_only" or ops is not None) else "fp16_only"

        cloned = clip.clone()
        wrapped_total = 0
        for inner in _iter_inner_models(cloned.cond_stage_model):
            wrapped_total += _instrument_backbone(inner)

        if wrapped_total == 0:
            log.info("[INT8-CLIP-SM75] no ConvRot256 INT8 layers found on CLIP; passing through")
            return (cloned,)

        def _attach_clip_wrappers(target_clip):
            orig_encode = target_clip.encode_from_tokens
            orig_clone = target_clip.clone

            @functools.wraps(orig_encode)
            def fast_encode_from_tokens(*args, **kwargs):
                st = {
                    "mode": effective_mode,
                    "wmma_max_tokens": int(wmma_max_tokens),
                    "rot_x_ref": None,
                    "rot_x_out": None,
                    "scratch": None,
                    "rot_calls": 0,
                    "rot_hits": 0,
                    "wmma_calls": 0,
                    "dequant_calls": 0,
                }
                tok = _ACTIVE_STATE_VAR.set(st)
                try:
                    return orig_encode(*args, **kwargs)
                finally:
                    _ACTIVE_STATE_VAR.reset(tok)
                    # Release temporary FP16 scratch immediately so diffusion models get full VRAM
                    st["rot_x_ref"] = None
                    st["rot_x_out"] = None
                    st["scratch"] = None
                    if st["wmma_calls"] or st["dequant_calls"]:
                        log.debug(
                            "[INT8-CLIP-SM75] encode done: mode=%s wmma=%d dq=%d rot_hits=%d/%d",
                            effective_mode,
                            st["wmma_calls"],
                            st["dequant_calls"],
                            st["rot_hits"],
                            st["rot_calls"] + st["rot_hits"],
                        )

            @functools.wraps(orig_clone)
            def fast_clone(*args, **kwargs):
                sub = orig_clone(*args, **kwargs)
                _attach_clip_wrappers(sub)
                return sub

            target_clip.encode_from_tokens = fast_encode_from_tokens
            target_clip.clone = fast_clone

        _attach_clip_wrappers(cloned)
        log.info(
            "[INT8-CLIP-SM75] patched CLIP (mode=%s, wmma_max_tokens=%d, layers=%d)",
            effective_mode,
            int(wmma_max_tokens),
            wrapped_total,
        )
        return (cloned,)


NODE_CLASS_MAPPINGS = {
    "INT8ClipFastSM75": INT8ClipFastSM75,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "INT8ClipFastSM75": "INT8 CLIP Fast (SM75)",
}
