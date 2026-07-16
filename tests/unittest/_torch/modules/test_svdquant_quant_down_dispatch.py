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

import pytest

from tensorrt_llm._torch.custom_ops.svdquant_quant_down_custom_op import (
    MEASURED_MKN_RANK32,
    SUPPORTED_SMS,
    select_svdquant_quant_down_route,
)


@pytest.mark.parametrize("sm_version", sorted(SUPPORTED_SMS))
@pytest.mark.parametrize("m,k,n", sorted(MEASURED_MKN_RANK32))
def test_auto_routes_only_measured_shapes(sm_version: int, m: int, k: int, n: int) -> None:
    assert select_svdquant_quant_down_route(
        "auto",
        available=True,
        sm_version=sm_version,
        m=m,
        k=k,
        n=n,
        rank=32,
    ) == ("fused", "measured_shape")


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"available": False}, "producer_unavailable"),
        ({"sm_version": 90}, "unsupported_sm90"),
        ({"rank": 16}, "unsupported_rank16"),
        ({"m": 57601}, "unmeasured_mkn"),
        ({"k": 5120}, "unmeasured_mkn"),
        ({"n": 8192}, "unmeasured_mkn"),
    ],
)
def test_auto_falls_back_fail_closed(kwargs: dict, reason: str) -> None:
    arguments = {
        "available": True,
        "sm_version": 103,
        "m": 57600,
        "k": 4096,
        "n": 4096,
        "rank": 32,
    }
    arguments.update(kwargs)
    assert select_svdquant_quant_down_route("auto", **arguments) == (
        "separate",
        reason,
    )


def test_explicit_rollback_always_selects_separate() -> None:
    assert select_svdquant_quant_down_route(
        "separate",
        available=True,
        sm_version=103,
        m=57600,
        k=4096,
        n=4096,
        rank=32,
    ) == ("separate", "forced_separate")


def test_forced_fused_rejects_unsupported_shape() -> None:
    with pytest.raises(RuntimeError, match="unmeasured_mkn"):
        select_svdquant_quant_down_route(
            "fused",
            available=True,
            sm_version=103,
            m=1,
            k=4096,
            n=4096,
            rank=32,
        )


def test_invalid_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be auto, fused, or separate"):
        select_svdquant_quant_down_route(
            "unknown",
            available=True,
            sm_version=103,
            m=57600,
            k=4096,
            n=4096,
            rank=32,
        )
