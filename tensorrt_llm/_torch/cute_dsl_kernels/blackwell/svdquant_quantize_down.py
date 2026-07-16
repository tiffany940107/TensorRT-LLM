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
"""Blackwell SVDQuant activation quantization + low-rank-down producer.

Each CTA owns one 128-row tile. TMA loads each raw BF16 X tile once into a
multi-consumer pipeline shared by a tcgen05 down GEMM and 512 quantization
threads. The two branches preserve the PR #15693 frontend semantics:

* BF16(X * PQS) -> PR #15693-exact NVFP4 payload + 128x4 physical SF;
* raw X @ BF16(L2 * PQS).T -> rank-16/32 FP32 accumulation and BF16 D.

The fail-closed contract supports SM100 and SM103, BF16, rank 16/32, the
registered Wan widths, the 128x4 SF layout, and the PR #15693 approximate
reciprocal path. M and the M-tile grid remain runtime values. The original
quantization + torch.mm path is retained as the rollback.

The implementation uses CuTe DSL helpers shipped by TensorRT-LLM's pinned
FlashInfer dependency, but keeps this SVDQuant producer in TensorRT-LLM so the
feature is delivered by a single repository commit.
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Union

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from flashinfer.cute_dsl.fp4_common import (
    bfloat2_mul,
    cvt_f32_to_e4m3,
    get_ptr_as_int64,
    get_smem_ptr_as_int32,
    ld_shared_v4_u32,
    nvfp4_compute_output_scale,
    pack_16bit_to_u32,
    rcp_approx_ftz,
    st_global_u64,
)
from flashinfer.cute_dsl.gemm_allreduce_two_shot import PersistentDenseGemmKernel
from flashinfer.quantization.quantization_cute_dsl_utils import (
    NVFP4_SF_VEC_SIZE,
    bfloat2_hmax_reduce_to_f32,
    bfloat2_max_abs_8,
    bfloat2x8_to_e2m1x16_packed,
    compute_sf_index_swizzled_128x4_gpu,
)


@cute.jit
def _nvfp4_standard_quant_from_amax(
    block_max: Float32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool,
) -> tuple:
    """Reproduce the approximate-reciprocal payload contract from PR #15693."""
    if cutlass.const_expr(disable_fp4_quant_fast_math):
        raise ValueError("PR #15693 requires the approximate reciprocal path")
    scale_float = global_scale * (block_max * rcp_approx_ftz(Float32(6.0)))
    scale_fp8_u32 = cvt_f32_to_e4m3(scale_float)
    scale_fp8 = Uint8(scale_fp8_u32 & Uint32(0xFF))
    output_scale = nvfp4_compute_output_scale(scale_fp8_u32, global_scale)
    return scale_fp8, output_scale


_REGISTERED_K = (4096, 5120, 6144, 11008, 13824, 16384)
_SUPPORTED_RANKS = (16, 32)
_ROW_TILE = 128
_SF_COL_TILE = 4
_K_TILE = 64
_ASYNC_THREADS = 512
_PQS_BYTES_PER_STAGE = _K_TILE * 2
_BF16_ELEMENT_BITS = 16
_BF16_ELEMENT_BYTES = _BF16_ELEMENT_BITS // 8
_MANUAL_X_VECTOR_ELEMENTS = 8
_MANUAL_X_VECTOR_BYTES = _MANUAL_X_VECTOR_ELEMENTS * _BF16_ELEMENT_BYTES
_MANUAL_X_STAGE_ELEMENTS = _ROW_TILE * _K_TILE
_SMEM_BUFFER_ALIGNMENT_BYTES = 1024
_MANUAL_X_SWIZZLE = (3, 4, 3)
_FAST_MATH_ENV = "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"
_FOUR_OVER_SIX_ENV = "FLASHINFER_NVFP4_4OVER6"
_DATA_ALIGNMENT = 16
_GLOBAL_SCALE_ALIGNMENT = 4


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _manual_flat_x_outer_shape(num_stages: int) -> tuple:
    """Return the exact CuTe A-layout shape required by manual-flat loads."""
    return ((_ROW_TILE, NVFP4_SF_VEC_SIZE), 1, _SF_COL_TILE, num_stages)


def _manual_flat_x_outer_stride() -> tuple:
    """Return the exact CuTe A-layout stride required by manual-flat loads."""
    return (
        (_K_TILE, 1),
        0,
        NVFP4_SF_VEC_SIZE,
        _MANUAL_X_STAGE_ELEMENTS,
    )


def _manual_flat_x_vector_offsets(stage: int, local_row: int, local_sf_col: int) -> tuple[int, int]:
    """Map one logical group16 to its two physical BF16 half8 offsets.

    This pure-Python mirror freezes the address formula used by the device
    loop.  It is intentionally not called by the runtime kernel.
    """
    row_xor = local_row & 7
    float4_0 = local_sf_col * 2
    stage_row_base = stage * _MANUAL_X_STAGE_ELEMENTS + local_row * _K_TILE
    return (
        stage_row_base + (float4_0 ^ row_xor) * _MANUAL_X_VECTOR_ELEMENTS,
        stage_row_base + ((float4_0 + 1) ^ row_xor) * _MANUAL_X_VECTOR_ELEMENTS,
    )


def _validate_manual_flat_x_layout_spec(
    *,
    is_bfloat16: bool,
    element_width_bits: int,
    swizzle: tuple[int, int, int],
    outer_shape: tuple,
    outer_stride: tuple,
    outer_cosize: int,
    num_stages: int,
    base_alignment_bytes: int,
) -> None:
    """Fail closed unless CuTe's A layout matches the manual address model.

    All arguments are compile-time values when called from ``__call__``.  The
    checks therefore add no instructions to the launched kernel.
    """
    expected_shape = _manual_flat_x_outer_shape(num_stages)
    expected_stride = _manual_flat_x_outer_stride()
    expected_cosize = num_stages * _MANUAL_X_STAGE_ELEMENTS
    contract = {
        "is_bfloat16": (is_bfloat16, True),
        "element_width_bits": (element_width_bits, _BF16_ELEMENT_BITS),
        "swizzle": (swizzle, _MANUAL_X_SWIZZLE),
        "outer_shape": (outer_shape, expected_shape),
        "outer_stride": (outer_stride, expected_stride),
        "outer_cosize": (outer_cosize, expected_cosize),
    }
    for field, (actual, expected) in contract.items():
        if actual != expected:
            raise ValueError(
                "quant-down manual-flat X layout contract violated: "
                f"{field}={actual!r}, expected {expected!r}"
            )

    if (
        base_alignment_bytes < _MANUAL_X_VECTOR_BYTES
        or base_alignment_bytes % _MANUAL_X_VECTOR_BYTES != 0
    ):
        raise ValueError(
            "quant-down manual-flat X layout contract violated: "
            f"base_alignment_bytes={base_alignment_bytes}, expected a multiple "
            f"of {_MANUAL_X_VECTOR_BYTES}"
        )
    if (expected_stride[0][0] * _BF16_ELEMENT_BYTES) % _MANUAL_X_VECTOR_BYTES != 0 or (
        expected_stride[3] * _BF16_ELEMENT_BYTES
    ) % _MANUAL_X_VECTOR_BYTES != 0:
        raise ValueError(
            "quant-down manual-flat X row and stage strides must preserve "
            f"{_MANUAL_X_VECTOR_BYTES}-byte alignment"
        )


def _tensor_byte_interval(tensor: torch.Tensor) -> tuple[int, int]:
    begin = int(tensor.data_ptr())
    return begin, begin + int(tensor.numel() * tensor.element_size())


def _overlaps(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    lhs_begin, lhs_end = _tensor_byte_interval(lhs)
    rhs_begin, rhs_end = _tensor_byte_interval(rhs)
    return max(lhs_begin, rhs_begin) < min(lhs_end, rhs_end)


def _validate_caller_output_overlaps(
    inputs: tuple[tuple[str, torch.Tensor], ...],
    outputs: tuple[tuple[str, torch.Tensor, bool], ...],
) -> None:
    """Reject aliases involving caller-owned output storage.

    Internally allocated outputs are live allocations returned by the PyTorch
    allocator, so they cannot overlap inputs or one another. Caller-provided
    outputs retain the full input and pairwise-output safety checks, in the
    same deterministic order as the original all-output scan.
    """
    for output_idx, (output_name, output, caller_owned) in enumerate(outputs):
        if not caller_owned:
            continue
        for input_name, input_tensor in inputs:
            if _overlaps(output, input_tensor):
                raise ValueError(f"{output_name} must not overlap {input_name}")
        for other_name, other, other_caller_owned in outputs[output_idx + 1 :]:
            if other_caller_owned and _overlaps(output, other):
                raise ValueError(f"{output_name} must not overlap {other_name}")


def _require_data_ptr_alignment(tensor: torch.Tensor, name: str, alignment: int) -> None:
    if tensor.data_ptr() % alignment != 0:
        raise ValueError(f"{name} must be at least {alignment}-byte aligned")


class Sm100SVDQuantQuantizeDownTmaUmmaKernel(PersistentDenseGemmKernel):
    """TMA + tcgen05 producer with runtime M and static registered K/rank."""

    def __init__(self, K: int, rank: int):
        if K not in _REGISTERED_K:
            raise ValueError(f"unsupported K={K}; registered widths={_REGISTERED_K}")
        if rank not in _SUPPORTED_RANKS:
            raise ValueError(f"unsupported rank={rank}; supported ranks={_SUPPORTED_RANKS}")
        super().__init__(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=False,
            mma_tiler_mn=(_ROW_TILE, rank),
            cluster_shape_mn=(1, 1),
            use_tma_store=True,
            all_reduce="none",
            # CUTLASS DSL names this the SM100 architecture-family target;
            # the generated family cubin is forward-compatible with SM103.
            sm_version="sm_100",
        )
        self.async_warp_id = tuple(range(16))
        self.epilog_warp_id = tuple(range(4))
        self.epilogue_warp_id = self.epilog_warp_id
        self.mma_warp_id = 16
        self.tma_warp_id = 17
        self.threads_per_cta = 18 * 32
        # Base GEMM reserves named barriers 0..2.  No all-reduce agent exists,
        # so barrier 3 orders the final PQS read before the aliased sD write.
        self.async_done_sync_bar_id = 3
        self.K = int(K)
        self.rank = int(rank)
        self.num_groups = self.K // NVFP4_SF_VEC_SIZE
        self.padded_sf_cols = _ceil_div(self.num_groups, _SF_COL_TILE) * _SF_COL_TILE
        self.disable_fp4_quant_fast_math = False

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mPreQuantScale: cute.Tensor,
        mL2Merged: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        mDown: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        num_m_tiles: Int32,
        mGlobalScale: cute.Tensor,
        stream,
    ):
        """Build runtime-M TMA descriptors and launch one CTA per M tile."""
        batch_count = 1
        x = cute.make_tensor(
            mInput.iterator,
            layout=cute.make_ordered_layout((M, self.K, batch_count), order=(1, 0, 2)),
        )
        l2 = cute.make_tensor(
            mL2Merged.iterator,
            layout=cute.make_ordered_layout((self.rank, self.K, batch_count), order=(1, 0, 2)),
        )
        down = cute.make_tensor(
            mDown.iterator,
            layout=cute.make_ordered_layout((M, self.rank, batch_count), order=(1, 0, 2)),
        )

        self.a_dtype = x.element_type
        self.b_dtype = l2.element_type
        self.c_dtype = down.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(x).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(l2).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(down)
        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type must match: {self.a_dtype} != {self.b_dtype}")
        if cutlass.const_expr(mPreQuantScale.element_type != self.a_dtype):
            raise TypeError("PQS and X must have the same element type")

        self._setup_attributes()
        self.buffer_align_bytes = _SMEM_BUFFER_ALIGNMENT_BYTES
        a_swizzle = self.a_smem_layout_staged.inner
        a_outer = self.a_smem_layout_staged.outer
        _validate_manual_flat_x_layout_spec(
            is_bfloat16=cutlass.const_expr(self.a_dtype == cutlass.BFloat16),
            element_width_bits=cutlass.const_expr(self.a_dtype.width),
            swizzle=(
                cutlass.const_expr(a_swizzle.num_bits),
                cutlass.const_expr(a_swizzle.num_base),
                cutlass.const_expr(a_swizzle.num_shift),
            ),
            outer_shape=cutlass.const_expr(a_outer.shape),
            outer_stride=cutlass.const_expr(a_outer.stride),
            outer_cosize=cutlass.const_expr(cute.cosize(a_outer)),
            num_stages=cutlass.const_expr(self.num_ab_stage),
            base_alignment_bytes=self.buffer_align_bytes,
        )
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            x,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            l2,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        pqs_smem_layout_staged = cute.make_layout((_K_TILE, self.num_ab_stage), stride=(1, _K_TILE))
        pqs_smem_layout = cute.slice_(pqs_smem_layout_staged, (None, 0))
        tma_atom_pqs, tma_tensor_pqs = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mPreQuantScale,
            pqs_smem_layout,
            (_K_TILE,),
        )

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        pqs_copy_size = cute.size_in_bytes(mPreQuantScale.element_type, pqs_smem_layout)
        if cutlass.const_expr(pqs_copy_size != _PQS_BYTES_PER_STAGE):
            raise ValueError("PQS TMA tile must contribute exactly 128 bytes")
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size + pqs_copy_size

        epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            down,
            epi_smem_layout,
            self.epi_tile,
        )

        d_smem_size = cute.cosize(self.c_smem_layout_staged.outer)
        pqs_smem_size = cute.cosize(pqs_smem_layout_staged)
        c_storage_size = max(d_smem_size, pqs_smem_size)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # sD and staged sPQS alias after a 512-thread rendezvous.
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, c_storage_size],
                self.buffer_align_bytes,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_pqs,
            tma_tensor_pqs,
            tma_atom_d,
            tma_tensor_d,
            mOutput,
            mScales,
            mGlobalScale,
            M,
            padded_M,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            pqs_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            lambda value: value,
        ).launch(
            grid=[num_m_tiles, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            max_number_threads=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def _consume_x_stages(
        self,
        x_pipeline,
        sX_flat: cute.Tensor,
        sPQS: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        mGlobalScale: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        k_tile_cnt,
        tidx,
        m_tile_idx,
    ) -> None:
        """Quantize every staged tile and release all 512 consumers."""
        x_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_ab_stage
        )
        global_scale = Float32(mGlobalScale[Int32(0)])

        for _ in cutlass.range(k_tile_cnt, unroll=1):
            x_pipeline.consumer_wait(x_consumer_state)

            # Each of the 512 async threads owns one group16 block in this
            # [128,64] stage.
            pqs_elem = (tidx % Int32(4)) * Int32(NVFP4_SF_VEC_SIZE)
            p0 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(0), x_consumer_state.index],
                sPQS[pqs_elem + Int32(1), x_consumer_state.index],
            )
            p1 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(2), x_consumer_state.index],
                sPQS[pqs_elem + Int32(3), x_consumer_state.index],
            )
            p2 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(4), x_consumer_state.index],
                sPQS[pqs_elem + Int32(5), x_consumer_state.index],
            )
            p3 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(6), x_consumer_state.index],
                sPQS[pqs_elem + Int32(7), x_consumer_state.index],
            )
            p4 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(8), x_consumer_state.index],
                sPQS[pqs_elem + Int32(9), x_consumer_state.index],
            )
            p5 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(10), x_consumer_state.index],
                sPQS[pqs_elem + Int32(11), x_consumer_state.index],
            )
            p6 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(12), x_consumer_state.index],
                sPQS[pqs_elem + Int32(13), x_consumer_state.index],
            )
            p7 = pack_16bit_to_u32(
                sPQS[pqs_elem + Int32(14), x_consumer_state.index],
                sPQS[pqs_elem + Int32(15), x_consumer_state.index],
            )

            # One [128,64] stage contains exactly 512 group16 blocks.
            for block_iter in cutlass.range_constexpr(1):
                block_idx = tidx + Int32(block_iter * _ASYNC_THREADS)
                local_row = block_idx // Int32(4)
                local_sf_col = block_idx % Int32(4)
                global_row = m_tile_idx * Int32(_ROW_TILE) + local_row
                global_sf_col = x_consumer_state.count * Int32(4) + local_sf_col
                sf_offset = compute_sf_index_swizzled_128x4_gpu(
                    global_row,
                    global_sf_col,
                    Int32(self.padded_sf_cols),
                )
                if global_row < M:
                    # The A layout printed by CUTLASS is
                    #   S<3,4,3> o ((128,16),1,4,stage):
                    #                ((64,1),0,16,8192).
                    # In BF16 byte addressing this maps the logical float4
                    # index f to f ^ (row & 7).  Each logical half8 remains
                    # contiguous, but the two half8 blocks can move/reorder;
                    # therefore derive both physical addresses independently.
                    # sX_flat is an unswizzled view of the same allocation so
                    # these already-physical offsets are applied exactly once.
                    row_xor = local_row & Int32(7)
                    float4_0 = local_sf_col * Int32(2)
                    float4_1 = float4_0 + Int32(1)
                    x_stage_row_base = x_consumer_state.index * Int32(
                        _ROW_TILE * _K_TILE
                    ) + local_row * Int32(_K_TILE)
                    x_offset_0 = x_stage_row_base + (float4_0 ^ row_xor) * Int32(8)
                    x_offset_8 = x_stage_row_base + (float4_1 ^ row_xor) * Int32(8)
                    x_addr_0 = get_smem_ptr_as_int32(sX_flat, x_offset_0)
                    x_addr_8 = get_smem_ptr_as_int32(sX_flat, x_offset_8)
                    h0, h1, h2, h3 = ld_shared_v4_u32(x_addr_0)
                    h4, h5, h6, h7 = ld_shared_v4_u32(x_addr_8)

                    h0 = bfloat2_mul(h0, p0)
                    h1 = bfloat2_mul(h1, p1)
                    h2 = bfloat2_mul(h2, p2)
                    h3 = bfloat2_mul(h3, p3)
                    h4 = bfloat2_mul(h4, p4)
                    h5 = bfloat2_mul(h5, p5)
                    h6 = bfloat2_mul(h6, p6)
                    h7 = bfloat2_mul(h7, p7)

                    block_max_h2 = bfloat2_max_abs_8(h0, h1, h2, h3, h4, h5, h6, h7)
                    block_max = bfloat2_hmax_reduce_to_f32(block_max_h2)
                    scale_fp8, output_scale = _nvfp4_standard_quant_from_amax(
                        block_max,
                        global_scale,
                        self.disable_fp4_quant_fast_math,
                    )
                    packed64 = bfloat2x8_to_e2m1x16_packed(
                        h0, h1, h2, h3, h4, h5, h6, h7, output_scale
                    )
                    mScales[sf_offset] = scale_fp8
                    row_output = mOutput[global_row, None]
                    out_base = global_sf_col * Int32(NVFP4_SF_VEC_SIZE // 2)
                    st_global_u64(get_ptr_as_int64(row_output, out_base), packed64)
                elif global_row < padded_M:
                    mScales[sf_offset] = Uint8(0)

            # All 512 async threads arrive exactly once per stage, including
            # OOB rows.  This invariant is required by the composite barrier.
            x_pipeline.consumer_release(x_consumer_state, pipeline.PipelineOp.AsyncThread)
            x_consumer_state.advance()

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mInput_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mL2_nkl: cute.Tensor,
        tma_atom_pqs: cute.CopyAtom,
        mPQS_k: cute.Tensor,
        tma_atom_d: cute.CopyAtom,
        mDown_mnl: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        mGlobalScale: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        cluster_layout_vmnk: cute.Layout,
        x_smem_layout_staged: cute.ComposedLayout,
        l2_smem_layout_staged: cute.ComposedLayout,
        pqs_smem_layout_staged: cute.Layout,
        d_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        epi_tile: cute.Tile,
        epilogue_op: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        m_tile_idx, _, _ = cute.arch.block_idx()

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_pqs)
            cpasync.prefetch_descriptor(tma_atom_d)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr

        x_pipeline = pipeline.PipelineTmaMultiConsumersAsync.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group_umma=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group_async=pipeline.CooperativeGroup(pipeline.Agent.Thread, _ASYNC_THREADS),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                # PipelineUmmaAsync counts cooperating epilogue warps here,
                # unlike PipelineTmaStore's thread-count producer group.
                pipeline.Agent.Thread,
                len(self.epilog_warp_id),
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        sD = storage.sC.get_tensor(d_smem_layout_staged.outer, swizzle=d_smem_layout_staged.inner)
        sX = storage.sA.get_tensor(x_smem_layout_staged.outer, swizzle=x_smem_layout_staged.inner)
        sX_flat = storage.sA.get_tensor(
            cute.make_layout((cute.cosize(x_smem_layout_staged.outer),), stride=(1,))
        )
        sL2 = storage.sB.get_tensor(
            l2_smem_layout_staged.outer, swizzle=l2_smem_layout_staged.inner
        )
        sPQS = storage.sC.get_tensor(pqs_smem_layout_staged)

        gX_mkl = cute.local_tile(
            mInput_mkl,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gL2_nkl = cute.local_tile(
            mL2_nkl,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        gD_mnl = cute.local_tile(
            mDown_mnl,
            cute.slice_(self.mma_tiler, (None, None, 0)),
            (None, None, None),
        )
        gPQS_k = cute.local_tile(mPQS_k, (_K_TILE,), (None,))
        k_tile_cnt = cute.size(gX_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(0)
        tCgX = thr_mma.partition_A(gX_mkl)
        tCgL2 = thr_mma.partition_B(gL2_nkl)
        tCgD = thr_mma.partition_C(gD_mnl)
        unit_cta_layout = cute.make_layout((1,))
        tXsX, tXgX = cpasync.tma_partition(
            tma_atom_a,
            0,
            unit_cta_layout,
            cute.group_modes(sX, 0, 3),
            cute.group_modes(tCgX, 0, 3),
        )
        tL2sL2, tL2gL2 = cpasync.tma_partition(
            tma_atom_b,
            0,
            unit_cta_layout,
            cute.group_modes(sL2, 0, 3),
            cute.group_modes(tCgL2, 0, 3),
        )
        tPQSsPQS, tPQSgPQS = cpasync.tma_partition(
            tma_atom_pqs,
            0,
            unit_cta_layout,
            cute.group_modes(sPQS, 0, 1),
            cute.group_modes(gPQS_k, 0, 1),
        )

        tCrX = tiled_mma.make_fragment_A(sX)
        tCrL2 = tiled_mma.make_fragment_B(sL2)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        cute.arch.barrier(
            barrier_id=self.cta_sync_bar_id,
            number_of_threads=self.threads_per_cta,
        )

        if warp_idx == self.tma_warp_id:
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            tXgX_tile = tXgX[(None, m_tile_idx, None, 0)]
            tL2gL2_tile = tL2gL2[(None, 0, None, 0)]
            for _ in cutlass.range(k_tile_cnt, unroll=1):
                x_pipeline.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_a,
                    tXgX_tile[(None, producer_state.count)],
                    tXsX[(None, producer_state.index)],
                    tma_bar_ptr=x_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_b,
                    tL2gL2_tile[(None, producer_state.count)],
                    tL2sL2[(None, producer_state.index)],
                    tma_bar_ptr=x_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_pqs,
                    tPQSgPQS[(None, producer_state.count)],
                    tPQSsPQS[(None, producer_state.index)],
                    tma_bar_ptr=x_pipeline.producer_get_barrier(producer_state),
                )
                producer_state.advance()
            x_pipeline.producer_tail(producer_state)

        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=32 * (1 + len(self.epilog_warp_id)),
            )
            tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc = tCtAcc_base[(None, None, None, 0)]
            x_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            acc_pipeline.producer_acquire(acc_producer_state)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _ in cutlass.range(k_tile_cnt, unroll=1):
                x_pipeline.consumer_wait(x_consumer_state)
                num_kblocks = cute.size(tCrX, mode=[2])
                for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                    kblock_coord = (
                        None,
                        None,
                        kblock_idx,
                        x_consumer_state.index,
                    )
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrX[kblock_coord],
                        tCrL2[kblock_coord],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                x_pipeline.consumer_release(x_consumer_state, pipeline.PipelineOp.TCGen05Mma)
                x_consumer_state.advance()
            acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < len(self.async_warp_id):
            if warp_idx < len(self.epilog_warp_id):
                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.alloc_tmem(
                        self.num_tmem_alloc_cols,
                        tmem_holding_buf,
                        is_two_cta=False,
                    )
                cute.arch.barrier(
                    barrier_id=self.tmem_ptr_sync_bar_id,
                    number_of_threads=32 * (1 + len(self.epilog_warp_id)),
                )

            self._consume_x_stages(
                x_pipeline,
                sX_flat,
                sPQS,
                mOutput,
                mScales,
                mGlobalScale,
                M,
                padded_M,
                k_tile_cnt,
                tidx,
                m_tile_idx,
            )
            cute.arch.barrier(
                barrier_id=self.async_done_sync_bar_id,
                number_of_threads=_ASYNC_THREADS,
            )

            if warp_idx < len(self.epilog_warp_id):
                tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    self.acc_dtype,
                    alignment=16,
                    ptr_to_buffer_holding_addr=tmem_holding_buf,
                )
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                d_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, 32 * len(self.epilog_warp_id)
                    ),
                )
                acc_consumer_state = utils.gemm.sm100.epilogue_tma_store(
                    self,
                    tidx,
                    warp_idx,
                    tma_atom_d,
                    tCtAcc_base,
                    sD,
                    tCgD,
                    epi_tile,
                    m_tile_idx,
                    epilogue_op,
                    (m_tile_idx, Int32(0), Int32(0)),
                    acc_consumer_state,
                    acc_pipeline,
                    d_pipeline,
                )
                d_pipeline.producer_tail()

                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                cute.arch.barrier(
                    barrier_id=self.epilog_sync_bar_id,
                    number_of_threads=32 * len(self.epilog_warp_id),
                )
                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.dealloc_tmem(
                        tmem_ptr,
                        self.num_tmem_alloc_cols,
                        is_two_cta=False,
                    )


@functools.cache
def _get_compiled_svdquant_quantize_down(K: int, rank: int):
    kernel = Sm100SVDQuantQuantizeDownTmaUmmaKernel(K, rank)
    sym_m = cute.sym_int()
    sym_sf_size = cute.sym_int()
    input_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, K), stride_order=(1, 0), assumed_align=16
    )
    pqs_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (K,), assumed_align=16)
    l2_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (rank, K), stride_order=(1, 0), assumed_align=16
    )
    output_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, K // 2), stride_order=(1, 0), assumed_align=16
    )
    scales_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_sf_size,), assumed_align=16
    )
    down_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, rank),
        stride_order=(1, 0),
        assumed_align=16,
    )
    global_scale_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel,
        input_fake,
        pqs_fake,
        l2_fake,
        output_fake,
        scales_fake,
        down_fake,
        Int32(1),
        Int32(_ROW_TILE),
        Int32(1),
        global_scale_fake,
        stream_fake,
        options="--opt-level 2 --enable-tvm-ffi",
    )


def _validate_output(
    value: Optional[torch.Tensor],
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if value is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if (
        value.dtype != dtype
        or tuple(value.shape) != shape
        or value.device != device
        or not value.is_cuda
        or not value.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous CUDA {dtype} with shape {shape} on {device}")
    return value


@torch.compiler.disable
def svdquant_quantize_down(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    l2_merged: torch.Tensor,
    *,
    out_xq: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
    out_d: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce exact NVFP4 activation bytes and a rank-16/32 BF16 down result.

    This API supports the PR #15693 quantization path only.
    The returned tensors are ``([M,K/2] uint8, [pad(M,128),K/16] uint8,
    [M,rank] bfloat16)``. The SF tensor's logical 2-D view contains the physical
    128x4 swizzle, matching :func:`nvfp4_quantize_cute_dsl` and K3 directly.
    Caller-provided output tensors are returned by identity and are never
    copied, which lets the current prepared state own ``out_d`` until P3 moves
    workspaces outside immutable state.
    """
    if os.environ.get(_FAST_MATH_ENV) == "1":
        raise RuntimeError(f"{_FAST_MATH_ENV}=1 is incompatible with the PR #15693 byte contract")
    if os.environ.get(_FOUR_OVER_SIX_ENV) == "1":
        raise RuntimeError(f"{_FOUR_OVER_SIX_ENV}=1 is unsupported by the bounded P2 producer")
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        raise ValueError("x must be a contiguous 2D CUDA bfloat16 tensor")
    M, K = (int(x.shape[0]), int(x.shape[1]))
    if M <= 0:
        raise ValueError("x must contain at least one row")
    if K not in _REGISTERED_K:
        raise ValueError(f"unsupported K={K}; registered widths={_REGISTERED_K}")
    capability = torch.cuda.get_device_capability(x.device)
    if capability not in ((10, 0), (10, 3)):
        raise RuntimeError(
            "svdquant_quantize_down requires SM100/B200 or SM103/B300; "
            f"got compute capability {capability}"
        )
    device = x.device
    _require_data_ptr_alignment(x, "x", _DATA_ALIGNMENT)

    if (
        not isinstance(global_scale, torch.Tensor)
        or global_scale.dtype != torch.float32
        or global_scale.numel() != 1
        or global_scale.device != device
        or not global_scale.is_cuda
        or not global_scale.is_contiguous()
    ):
        raise ValueError("global_scale must be one contiguous CUDA float32 element on x.device")
    _require_data_ptr_alignment(global_scale, "global_scale", _GLOBAL_SCALE_ALIGNMENT)
    if (
        not isinstance(pre_quant_scale, torch.Tensor)
        or pre_quant_scale.dtype != torch.bfloat16
        or tuple(pre_quant_scale.shape) != (K,)
        or pre_quant_scale.device != device
        or not pre_quant_scale.is_cuda
        or not pre_quant_scale.is_contiguous()
    ):
        raise ValueError(f"pre_quant_scale must be contiguous CUDA bfloat16 with shape {(K,)}")
    _require_data_ptr_alignment(pre_quant_scale, "pre_quant_scale", _DATA_ALIGNMENT)
    if not isinstance(l2_merged, torch.Tensor) or l2_merged.ndim != 2:
        raise TypeError("l2_merged must be a 2D torch.Tensor")
    rank = int(l2_merged.shape[0])
    if rank not in _SUPPORTED_RANKS:
        raise ValueError(f"unsupported rank={rank}; supported ranks={_SUPPORTED_RANKS}")
    if (
        l2_merged.dtype != torch.bfloat16
        or tuple(l2_merged.shape) != (rank, K)
        or l2_merged.device != device
        or not l2_merged.is_cuda
        or not l2_merged.is_contiguous()
    ):
        raise ValueError(f"l2_merged must be contiguous CUDA bfloat16 with shape {(rank, K)}")
    _require_data_ptr_alignment(l2_merged, "l2_merged", _DATA_ALIGNMENT)

    padded_m = _ceil_div(M, _ROW_TILE) * _ROW_TILE
    xq = _validate_output(
        out_xq,
        name="out_xq",
        shape=(M, K // 2),
        dtype=torch.uint8,
        device=device,
    )
    sf = _validate_output(
        out_sf,
        name="out_sf",
        shape=(padded_m, K // NVFP4_SF_VEC_SIZE),
        dtype=torch.uint8,
        device=device,
    )
    down = _validate_output(
        out_d,
        name="out_d",
        shape=(M, rank),
        dtype=torch.bfloat16,
        device=device,
    )
    _require_data_ptr_alignment(xq, "out_xq", _DATA_ALIGNMENT)
    _require_data_ptr_alignment(sf, "out_sf", _DATA_ALIGNMENT)
    _require_data_ptr_alignment(down, "out_d", _DATA_ALIGNMENT)

    caller_owned_outputs = (
        out_xq is not None,
        out_sf is not None,
        out_d is not None,
    )
    if any(caller_owned_outputs):
        _validate_caller_output_overlaps(
            (
                ("x", x),
                ("global_scale", global_scale),
                ("pre_quant_scale", pre_quant_scale),
                ("l2_merged", l2_merged),
            ),
            (
                ("out_xq", xq, caller_owned_outputs[0]),
                ("out_sf", sf, caller_owned_outputs[1]),
                ("out_d", down, caller_owned_outputs[2]),
            ),
        )

    with torch.cuda.device(device):
        compiled = _get_compiled_svdquant_quantize_down(K, rank)
        num_m_tiles = padded_m // _ROW_TILE
        compiled(
            x,
            pre_quant_scale,
            l2_merged,
            xq,
            sf.view(-1),
            down,
            M,
            padded_m,
            num_m_tiles,
            global_scale,
        )
    return xq, sf, down


__all__ = ["svdquant_quantize_down"]
