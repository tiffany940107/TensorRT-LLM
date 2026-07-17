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

#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__

#include "cutlass/arch/arch.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/gemm.h"

#include "nvfp4_svdquant_gemm_collective_sm103.h"
#include "nvfp4_svdquant_gemm_epilogue_sm103.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/cutlass_kernels/include/nvfp4_svdquant_gemm.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace sm103K768Fused
{
using namespace cute;

using Arch = cutlass::arch::Sm103;
using ElementType = cutlass::float_e2m1_t;
using SfType = cutlass::float_ue4m3_t;
using OutputType = cutlass::bfloat16_t;
using AccumulatorType = float;
using ComputeType = float;
using ElementC = void;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;

constexpr int kAlignmentA = 32;
constexpr int kAlignmentB = 32;
constexpr int kAlignmentC = 8;
// STORE256 (1/3): 16 BF16 elements * 16 bits = 256 bits. This is the compile-time D-vector alignment passed
// to CUTLASS. The no-SMEM epilogue writes D directly from registers; the TMA schedule below only loads the
// mainloop operands.
constexpr int kAlignmentD = 16;
constexpr int kAlignmentBias = 8;
constexpr size_t kOutputAlignmentBytes = kAlignmentD * sizeof(OutputType);
constexpr size_t kBiasAlignmentBytes = kAlignmentBias * sizeof(OutputType);
static_assert(kOutputAlignmentBytes == 32, "SM103 256-bit output store requires 32-byte vectors");

template <bool TwoSm>
struct Config
{
    using MmaTileShape = cute::conditional_t<TwoSm, Shape<_256, _256, _768>, Shape<_128, _256, _768>>;
    using ClusterShape = Shape<int, int, _1>;
    using EpilogueSchedule = cute::conditional_t<TwoSm, cutlass::epilogue::NoSmemWarpSpecialized2Sm,
        cutlass::epilogue::NoSmemWarpSpecialized1Sm>;
    using MainloopSchedule
        = cute::conditional_t<TwoSm, cutlass::gemm::KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103,
            cutlass::gemm::KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103>;
    using FusionOperation = sm103SvdquantEpilogue::LinCombPerColBiasF32x2Operation<OutputType, float, OutputType,
        ElementC, float, kAlignmentBias>;
    // STORE256 (2/3): CollectiveBuilder forwards kAlignmentD as AlignmentD_. For this no-SMEM layout,
    // cutlass/epilogue/collective/sm100_epilogue_nosmem.hpp computes a uint256_t VecType and selects
    // Copy_Atom<SM100_STORE_256bit_CACHE_NOALLOCATION, OutputType>, which lowers to STG.E...256 in SASS.
    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<Arch, cutlass::arch::OpClassTensorOp, MmaTileShape,
            ClusterShape, Shape<_128, _64>, AccumulatorType, ComputeType, ElementC, LayoutC, kAlignmentC, OutputType,
            LayoutC, kAlignmentD, EpilogueSchedule, FusionOperation>::CollectiveOp;
    using CollectiveMainloopBase = typename cutlass::gemm::collective::CollectiveBuilder<Arch,
        cutlass::arch::OpClassBlockScaledTensorOp, cute::tuple<ElementType, SfType>, LayoutA, kAlignmentA,
        cute::tuple<ElementType, SfType>, LayoutB, kAlignmentB, AccumulatorType, MmaTileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename CollectiveEpilogue::SharedStorage))>,
        MainloopSchedule>::CollectiveOp;
    using CollectiveMainloop = Collective<CollectiveMainloopBase>;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop,
        CollectiveEpilogue, cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

struct Tactic
{
    bool twoSm;
    dim3 cluster;
    dim3 fallback;
    char const* name;
};

constexpr Tactic kTactics[] = {
    {false, dim3(1, 1, 1), dim3(1, 1, 1), "sm103_fused_1sm_128x256x768_cluster_1x1"},
    {false, dim3(1, 2, 1), dim3(1, 1, 1), "sm103_fused_1sm_128x256x768_cluster_1x2"},
    {true, dim3(2, 1, 1), dim3(2, 1, 1), "sm103_fused_2sm_256x256x768_cluster_2x1"},
    {true, dim3(2, 2, 1), dim3(2, 1, 1), "sm103_fused_2sm_256x256x768_cluster_2x2"},
    {false, dim3(1, 4, 1), dim3(1, 1, 1), "sm103_fused_1sm_128x256x768_cluster_1x4"},
    {true, dim3(4, 2, 1), dim3(2, 1, 1), "sm103_fused_2sm_256x256x768_cluster_4x2"},
    {true, dim3(2, 4, 1), dim3(2, 1, 1), "sm103_fused_2sm_256x256x768_cluster_2x4"},
    {true, dim3(4, 4, 1), dim3(2, 1, 1), "sm103_fused_2sm_256x256x768_cluster_4x4"},
    {true, dim3(4, 1, 1), dim3(2, 1, 1), "sm103_fused_2sm_256x256x768_cluster_4x1"},
};

constexpr int kNumTactics = static_cast<int>(sizeof(kTactics) / sizeof(kTactics[0]));

Tactic const& getTactic(int index)
{
    if (index < 0 || index >= kNumTactics)
    {
        throw std::invalid_argument("SM103 K768 fused: invalid tactic");
    }
    return kTactics[index];
}

void requireSm103()
{
    int device = 0;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess)
    {
        throw std::runtime_error("SM103 K768 fused: cudaGetDevice failed");
    }
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess || properties.major != 10 || properties.minor != 3)
    {
        throw std::runtime_error("SM103 K768 fused requires compute capability 10.3");
    }
}

void requireAligned(void const* pointer, size_t alignment, char const* name)
{
    if (reinterpret_cast<uintptr_t>(pointer) % alignment != 0)
    {
        throw std::invalid_argument(std::string("SM103 K768 fused: ") + name + " does not meet alignment requirement");
    }
}

template <class Gemm>
typename Gemm::Arguments makeArguments(void* output, void const* a, void const* b, void const* sfa, void const* sfb,
    float const* alpha, void const* d, void const* l1, void const* bias, int m, int n, int k, Tactic const& tactic)
{
    using Mainloop = typename Gemm::GemmKernel::CollectiveMainloop;
    using ScaleConfig = typename Mainloop::Sm1xxBlkScaledConfig;

    typename Gemm::Arguments arguments{};
    arguments.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    arguments.problem_shape = cute::make_shape(m, n, k, 1);
    arguments.mainloop.ptr_A = static_cast<ElementType const*>(a);
    arguments.mainloop.ptr_B = static_cast<ElementType const*>(b);
    arguments.mainloop.ptr_SFA = static_cast<SfType const*>(sfa);
    arguments.mainloop.ptr_SFB = static_cast<SfType const*>(sfb);
    arguments.mainloop.dA = cute::make_int_tuple_from<typename Gemm::GemmKernel::StrideA>(k, 0);
    arguments.mainloop.dB = cute::make_int_tuple_from<typename Gemm::GemmKernel::StrideB>(k, 0);
    arguments.mainloop.layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(arguments.problem_shape);
    arguments.mainloop.layout_SFB = ScaleConfig::tile_atom_to_shape_SFB(arguments.problem_shape);
    arguments.mainloop.ptr_D = static_cast<cutlass::bfloat16_t const*>(d);
    arguments.mainloop.dD = cute::make_stride(int64_t(32), cute::_1{}, int64_t(m) * 32);
    arguments.mainloop.ptr_L1 = static_cast<cutlass::bfloat16_t const*>(l1);
    arguments.mainloop.dL1 = cute::make_stride(int64_t(32), cute::_1{}, int64_t(n) * 32);

    arguments.epilogue.ptr_C = nullptr;
    arguments.epilogue.ptr_D = static_cast<OutputType*>(output);
    arguments.epilogue.dC = cute::make_int_tuple_from<typename Gemm::GemmKernel::StrideC>(n, 0);
    arguments.epilogue.dD = arguments.epilogue.dC;
    arguments.epilogue.thread.alpha = 1.0F;
    arguments.epilogue.thread.beta = 0.0F;
    arguments.epilogue.thread.alpha_ptr = alpha;
    arguments.epilogue.thread.beta_ptr = nullptr;
    arguments.epilogue.thread.bias_ptr = static_cast<OutputType const*>(bias);

    if constexpr (!std::is_const_v<decltype(arguments.scheduler.max_swizzle_size)>)
    {
        arguments.scheduler.max_swizzle_size = 1;
    }
    if constexpr (!std::is_const_v<decltype(arguments.scheduler.raster_order)>)
    {
        using RasterOrder = decltype(arguments.scheduler.raster_order);
        arguments.scheduler.raster_order = RasterOrder::Heuristic;
    }
    arguments.hw_info.cluster_shape = tactic.cluster;
    arguments.hw_info.cluster_shape_fallback = tactic.fallback;
    return arguments;
}

template <class Configuration>
size_t getWorkspaceSize(int m, int n, int k, Tactic const& tactic)
{
    using Gemm = typename Configuration::Gemm;
    Gemm gemm;
    auto arguments = makeArguments<Gemm>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k, tactic);
    return gemm.get_workspace_size(arguments);
}

template <class Configuration>
void run(void* output, void const* a, void const* b, void const* sfa, void const* sfb, float const* alpha,
    void const* d, void const* l1, void const* bias, int m, int n, int k, char* workspace, size_t workspaceBytes,
    cudaStream_t stream, bool enablePdl, Tactic const& tactic)
{
    using Gemm = typename Configuration::Gemm;
    Gemm gemm;
    auto arguments = makeArguments<Gemm>(output, a, b, sfa, sfb, alpha, d, l1, bias, m, n, k, tactic);
    size_t const required = gemm.get_workspace_size(arguments);
    if (workspaceBytes < required)
    {
        throw std::invalid_argument("SM103 K768 fused: insufficient workspace");
    }
    cutlass::Status status = gemm.can_implement(arguments);
    if (status != cutlass::Status::kSuccess)
    {
        throw std::runtime_error(
            std::string("SM103 K768 fused: can_implement failed: ") + cutlassGetStatusString(status));
    }
    status = gemm.initialize(arguments, workspace, stream);
    if (status != cutlass::Status::kSuccess)
    {
        throw std::runtime_error(std::string("SM103 K768 fused: initialize failed: ") + cutlassGetStatusString(status));
    }
    status = gemm.run(arguments, workspace, stream, nullptr, enablePdl);
    if (status != cutlass::Status::kSuccess)
    {
        throw std::runtime_error(std::string("SM103 K768 fused: run failed: ") + cutlassGetStatusString(status));
    }
}

} // namespace sm103K768Fused

TRTLLM_NAMESPACE_BEGIN

namespace kernels::cutlass_kernels
{
size_t nvfp4_svdquant_gemm_sm103_workspace_size(int m, int n, int k, int tacticId)
{
    if (m <= 0 || n <= 0 || k <= 0 || n % sm103K768Fused::kAlignmentD != 0)
    {
        throw std::invalid_argument("SM103 K768 fused: invalid workspace arguments");
    }
    sm103K768Fused::requireSm103();
    auto const& tactic = sm103K768Fused::getTactic(tacticId);
    return tactic.twoSm ? sm103K768Fused::getWorkspaceSize<sm103K768Fused::Config<true>>(m, n, k, tactic)
                        : sm103K768Fused::getWorkspaceSize<sm103K768Fused::Config<false>>(m, n, k, tactic);
}

void nvfp4_svdquant_gemm_sm103_run(void* output, void const* a, void const* b, void const* sfa, void const* sfb,
    float const* alpha, void const* d, void const* l1, void const* bias, int m, int n, int k, char* workspace,
    size_t workspaceBytes, cudaStream_t stream, int tacticId)
{
    if (output == nullptr || a == nullptr || b == nullptr || sfa == nullptr || sfb == nullptr || alpha == nullptr
        || d == nullptr || l1 == nullptr || m <= 0 || n <= 0 || k <= 0 || n % sm103K768Fused::kAlignmentD != 0)
    {
        throw std::invalid_argument("SM103 K768 fused: invalid run arguments");
    }
    sm103K768Fused::requireSm103();
    // STORE256 (3/3): the base pointer and every row start must remain 32-byte aligned. The n % 16 checks
    // above make the BF16 row stride a multiple of 32 bytes.
    sm103K768Fused::requireAligned(output, sm103K768Fused::kOutputAlignmentBytes, "output");
    if (bias != nullptr)
    {
        sm103K768Fused::requireAligned(bias, sm103K768Fused::kBiasAlignmentBytes, "bias");
    }
    auto const& tactic = sm103K768Fused::getTactic(tacticId);
    auto const launch = [&](auto configuration)
    {
        using Configuration = decltype(configuration);
        sm103K768Fused::run<Configuration>(output, a, b, sfa, sfb, alpha, d, l1, bias, m, n, k, workspace,
            workspaceBytes, stream, tensorrt_llm::common::getEnvEnablePDL(), tactic);
    };
    if (tactic.twoSm)
    {
        launch(sm103K768Fused::Config<true>{});
    }
    else
    {
        launch(sm103K768Fused::Config<false>{});
    }
}

} // namespace kernels::cutlass_kernels

TRTLLM_NAMESPACE_END
