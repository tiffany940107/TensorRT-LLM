# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CuTe DSL SVDQuant frontend registration and fail-closed dispatch."""

from __future__ import annotations

from typing import Literal

import torch

Route = Literal["fused", "separate"]

SUPPORTED_SMS = frozenset((100, 103))

# Automatic promotion is intentionally limited to the exact rank-32 Wan
# shapes validated on both B200 and B300. Other shapes retain the original
# quantization + torch.mm frontend until they have equivalent evidence.
MEASURED_MKN_RANK32 = frozenset(
    {
        (57600, 4096, 4096),
        (57600, 4096, 11008),
        (57600, 11008, 4096),
        (165968, 4096, 4096),
        (165968, 4096, 11008),
        (165968, 11008, 4096),
        (14400, 6144, 16384),
        (57600, 6144, 4096),
        (57600, 6144, 16384),
        (14400, 16384, 6144),
        (57600, 4096, 6144),
        (57600, 16384, 6144),
        (14400, 6144, 6144),
        (57600, 6144, 6144),
    }
)

try:
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.svdquant_quantize_down import (
        svdquant_quantize_down as _svdquant_quantize_down,
    )

    IS_SVDQUANT_QUANT_DOWN_AVAILABLE = True
    SVDQUANT_QUANT_DOWN_IMPORT_ERROR = ""
except (ImportError, OSError) as error:
    _svdquant_quantize_down = None
    IS_SVDQUANT_QUANT_DOWN_AVAILABLE = False
    SVDQUANT_QUANT_DOWN_IMPORT_ERROR = repr(error)


def select_svdquant_quant_down_route(
    requested: str,
    *,
    available: bool,
    sm_version: int,
    m: int,
    k: int,
    n: int,
    rank: int,
) -> tuple[Route, str]:
    """Select the measured fused route or the original separate frontend.

    ``auto`` never extrapolates beyond the validated matrix. ``fused`` is a
    diagnostic override that fails closed rather than silently changing route.
    """
    if requested not in ("auto", "fused", "separate"):
        raise ValueError(
            "TRTLLM_SVDQUANT_QUANT_DOWN_BACKEND must be auto, fused, or "
            f"separate; got {requested!r}"
        )
    if requested == "separate":
        return "separate", "forced_separate"

    reasons = []
    if not available:
        reasons.append("producer_unavailable")
    if sm_version not in SUPPORTED_SMS:
        reasons.append(f"unsupported_sm{sm_version}")
    if rank != 32:
        reasons.append(f"unsupported_rank{rank}")
    if (m, k, n) not in MEASURED_MKN_RANK32:
        reasons.append("unmeasured_mkn")

    if reasons:
        reason = ",".join(reasons)
        if requested == "fused":
            raise RuntimeError(f"forced fused SVDQuant frontend rejected: {reason}")
        return "separate", reason
    return "fused", "measured_shape"


@torch.library.custom_op(
    "trtllm::svdquant_quantize_down_cute_dsl",
    mutates_args=(),
    device_types="cuda",
)
def svdquant_quantize_down_cute_dsl(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    l2_merged: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize activations and compute the BF16 low-rank-down projection."""
    if _svdquant_quantize_down is None:
        raise RuntimeError(
            f"SVDQuant CuTe DSL producer is unavailable: {SVDQUANT_QUANT_DOWN_IMPORT_ERROR}"
        )
    return _svdquant_quantize_down(
        x,
        global_scale,
        pre_quant_scale,
        l2_merged,
    )


@torch.library.register_fake("trtllm::svdquant_quantize_down_cute_dsl")
def _(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    l2_merged: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del global_scale, pre_quant_scale
    m, k = x.shape
    rank = l2_merged.shape[0]
    padded_m = ((m + 127) // 128) * 128
    return (
        x.new_empty((m, k // 2), dtype=torch.uint8),
        x.new_empty((padded_m, k // 16), dtype=torch.uint8),
        x.new_empty((m, rank), dtype=torch.bfloat16),
    )


@torch.library.custom_op(
    "trtllm::svdquant_quantize_down_cute_dsl_out",
    mutates_args=("out_xq", "out_sf", "out_d"),
    device_types="cuda",
)
def svdquant_quantize_down_cute_dsl_out(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    l2_merged: torch.Tensor,
    out_xq: torch.Tensor,
    out_sf: torch.Tensor,
    out_d: torch.Tensor,
) -> None:
    """Write the fused frontend results into caller-owned output buffers."""
    if _svdquant_quantize_down is None:
        raise RuntimeError(
            f"SVDQuant CuTe DSL producer is unavailable: {SVDQUANT_QUANT_DOWN_IMPORT_ERROR}"
        )
    _svdquant_quantize_down(
        x,
        global_scale,
        pre_quant_scale,
        l2_merged,
        out_xq=out_xq,
        out_sf=out_sf,
        out_d=out_d,
    )


@torch.library.register_fake("trtllm::svdquant_quantize_down_cute_dsl_out")
def _(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    l2_merged: torch.Tensor,
    out_xq: torch.Tensor,
    out_sf: torch.Tensor,
    out_d: torch.Tensor,
) -> None:
    del x, global_scale, pre_quant_scale, l2_merged, out_xq, out_sf, out_d


__all__ = [
    "IS_SVDQUANT_QUANT_DOWN_AVAILABLE",
    "MEASURED_MKN_RANK32",
    "SUPPORTED_SMS",
    "select_svdquant_quant_down_route",
    "svdquant_quantize_down_cute_dsl",
    "svdquant_quantize_down_cute_dsl_out",
]
