/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/functional.h"

#include <cstdint>

namespace sm103SvdquantEpilogue
{

// CUTLASS's generic paired-FP32 helper is not selected for an SM103A
// translation unit. Keep the instruction selection local to this epilogue.
template <class Value>
struct PackedF32x2MultiplyAdd : cutlass::homogeneous_multiply_add<Value>
{
};

template <int Size>
struct PackedF32x2MultiplyAdd<cutlass::Array<float, Size>>
{
    static_assert(Size % 2 == 0, "f32x2 multiply-add requires an even fragment size");

    CUTLASS_HOST_DEVICE cutlass::Array<float, Size> operator()(cutlass::Array<float, Size> const& lhs,
        cutlass::Array<float, Size> const& rhs, cutlass::Array<float, Size> const& addend) const
    {
        cutlass::Array<float, Size> result;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        union PackedFloat2
        {
            float2 values;
            unsigned long long bits;
        };

        CUTLASS_PRAGMA_UNROLL
        for (int index = 0; index < Size; index += 2)
        {
            PackedFloat2 lhsPair{};
            PackedFloat2 rhsPair{};
            PackedFloat2 addendPair{};
            PackedFloat2 resultPair{};
            lhsPair.values = make_float2(lhs[index], lhs[index + 1]);
            rhsPair.values = make_float2(rhs[index], rhs[index + 1]);
            addendPair.values = make_float2(addend[index], addend[index + 1]);
            asm volatile("fma.rn.f32x2 %0, %1, %2, %3;"
                         : "=l"(resultPair.bits)
                         : "l"(lhsPair.bits), "l"(rhsPair.bits), "l"(addendPair.bits));
            result[index] = resultPair.values.x;
            result[index + 1] = resultPair.values.y;
        }
#else
        cutlass::multiply_add<float> multiplyAdd;
        CUTLASS_PRAGMA_UNROLL
        for (int index = 0; index < Size; ++index)
        {
            result[index] = multiplyAdd(lhs[index], rhs[index], addend[index]);
        }
#endif
        return result;
    }
};

// Preserve LinCombPerColBias's callback tree and shared-storage layout while
// selecting paired FP32 FMA only for the inner alpha * accumulator + bias node.
template <class CtaTileShapeMNK, class ElementOutput, class ElementCompute, class ElementBias = ElementOutput,
    class ElementSource = ElementOutput, class ElementScalar = ElementCompute, int AlignmentBias = 8,
    cutlass::FloatRoundStyle RoundStyle = cutlass::FloatRoundStyle::round_to_nearest>
struct LinCombPerColBiasF32x2Compatible
    : cutlass::epilogue::fusion::Sm90EVT<cutlass::epilogue::fusion::Sm90Compute<cutlass::homogeneous_multiply_add,
                                             ElementOutput, ElementCompute, RoundStyle>,
          cutlass::epilogue::fusion::Sm90ScalarBroadcast<ElementScalar, cute::Stride<cute::_0, cute::_0, int64_t>>,
          cutlass::epilogue::fusion::Sm90SrcFetch<ElementSource>,
          cutlass::epilogue::fusion::Sm90EVT<cutlass::epilogue::fusion::Sm90Compute<PackedF32x2MultiplyAdd,
                                                 ElementCompute, ElementCompute, RoundStyle>,
              cutlass::epilogue::fusion::Sm90ScalarBroadcast<ElementScalar, cute::Stride<cute::_0, cute::_0, int64_t>>,
              cutlass::epilogue::fusion::Sm90AccFetch,
              cutlass::epilogue::fusion::Sm90RowBroadcast<0, CtaTileShapeMNK, ElementBias, ElementCompute,
                  cute::Stride<cute::_0, cute::_1, int64_t>, AlignmentBias>>>
{
    using Impl = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::homogeneous_multiply_add, ElementOutput, ElementCompute,
            RoundStyle>,
        cutlass::epilogue::fusion::Sm90ScalarBroadcast<ElementScalar, cute::Stride<cute::_0, cute::_0, int64_t>>,
        cutlass::epilogue::fusion::Sm90SrcFetch<ElementSource>,
        cutlass::epilogue::fusion::Sm90EVT<
            cutlass::epilogue::fusion::Sm90Compute<PackedF32x2MultiplyAdd, ElementCompute, ElementCompute, RoundStyle>,
            cutlass::epilogue::fusion::Sm90ScalarBroadcast<ElementScalar, cute::Stride<cute::_0, cute::_0, int64_t>>,
            cutlass::epilogue::fusion::Sm90AccFetch,
            cutlass::epilogue::fusion::Sm90RowBroadcast<0, CtaTileShapeMNK, ElementBias, ElementCompute,
                cute::Stride<cute::_0, cute::_1, int64_t>, AlignmentBias>>>;

    struct Arguments
    {
        ElementScalar alpha = ElementScalar(1);
        ElementScalar beta = ElementScalar(0);
        ElementScalar const* alpha_ptr = nullptr;
        ElementScalar const* beta_ptr = nullptr;

        using StrideAlpha = cute::Stride<cute::_0, cute::_0, int64_t>;
        using StrideBeta = cute::Stride<cute::_0, cute::_0, int64_t>;
        StrideAlpha dAlpha = {cute::_0{}, cute::_0{}, 0};
        StrideBeta dBeta = {cute::_0{}, cute::_0{}, 0};

        using StrideBias = cute::Stride<cute::_0, cute::_1, int64_t>;
        ElementBias const* bias_ptr = nullptr;
        StrideBias dBias = {};

        operator typename Impl::Arguments() const
        {
            return {{{beta}, {beta_ptr}, {dBeta}}, {},
                {{{alpha}, {alpha_ptr}, {dAlpha}}, {}, {bias_ptr, ElementBias(0), dBias}, {}}, {}};
        }
    };

    using Impl::Impl;
};

template <class ElementOutput, class ElementCompute, class ElementBias = ElementOutput,
    class ElementSource = ElementOutput, class ElementScalar = ElementCompute, int AlignmentBias = 8,
    cutlass::FloatRoundStyle RoundStyle = cutlass::FloatRoundStyle::round_to_nearest>
struct LinCombPerColBiasF32x2Operation : cutlass::epilogue::fusion::LinCombPerColBias<ElementOutput, ElementCompute,
                                             ElementBias, ElementSource, ElementScalar, AlignmentBias, RoundStyle>
{
};

} // namespace sm103SvdquantEpilogue

namespace cutlass::epilogue::fusion
{

template <int StagesC, int StagesD, int FragmentSize, bool ReuseSmemC, bool DelayTmaStore, class ElementOutput,
    class ElementCompute, class ElementBias, class ElementSource, class ElementScalar, int AlignmentBias,
    FloatRoundStyle RoundStyle, class CtaTileShapeMNK, class EpilogueTile>
struct FusionCallbacks<epilogue::Sm90TmaWarpSpecialized<StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>,
    sm103SvdquantEpilogue::LinCombPerColBiasF32x2Operation<ElementOutput, ElementCompute, ElementBias, ElementSource,
        ElementScalar, AlignmentBias, RoundStyle>,
    CtaTileShapeMNK, EpilogueTile>
    : sm103SvdquantEpilogue::LinCombPerColBiasF32x2Compatible<CtaTileShapeMNK, ElementOutput, ElementCompute,
          ElementBias, ElementSource, ElementScalar, AlignmentBias, RoundStyle>
{
    using Impl = sm103SvdquantEpilogue::LinCombPerColBiasF32x2Compatible<CtaTileShapeMNK, ElementOutput, ElementCompute,
        ElementBias, ElementSource, ElementScalar, AlignmentBias, RoundStyle>;
    using Operation = sm103SvdquantEpilogue::LinCombPerColBiasF32x2Operation<ElementOutput, ElementCompute, ElementBias,
        ElementSource, ElementScalar, AlignmentBias, RoundStyle>;
    using Impl::Impl;
};

} // namespace cutlass::epilogue::fusion
