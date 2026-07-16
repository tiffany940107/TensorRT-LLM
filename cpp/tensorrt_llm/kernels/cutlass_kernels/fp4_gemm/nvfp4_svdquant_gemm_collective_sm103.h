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

#include "cutlass/cutlass.h"
#include "cutlass/gemm/collective/builders/sm100_common.inl"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/kernel_hardware_info.h"

#include "cute/algorithm/gemm.hpp"
#include "cute/atom/copy_traits_sm100_tma.hpp"

#include <cstdint>
#include <utility>

namespace sm103K768Fused
{
using namespace cute;

// Extend the stock SM103 Ultra K768 collective without changing its residual
// AB/SF dataflow. One extra AB-pipeline stage is appended after the residual
// K-loop. That stage contains rank-32 BF16 D/L1 operands and is accumulated
// into the same FP32 TMEM accumulator before the stock epilogue runs.
template <class Base_>
struct Collective : Base_
{
    using Base = Base_;
    using BaseArguments = typename Base::Arguments;
    using BaseParams = typename Base::Params;
    using DispatchPolicy = typename Base::DispatchPolicy;
    using TileShape = typename Base::TileShape;
    using TiledMma = typename Base::TiledMma;
    using AtomThrShapeMNK = typename Base::AtomThrShapeMNK;
    using CtaShape_MNK = typename Base::CtaShape_MNK;
    using ClusterShape = typename DispatchPolicy::ClusterShape;
    using MainloopABPipeline = typename Base::MainloopABPipeline;
    using MainloopABPipelineState = typename Base::MainloopABPipelineState;
    using TensorStorage = typename Base::TensorStorage;
    using PipelineStorage = typename Base::PipelineStorage;
    using SharedStorage = typename Base::SharedStorage;
    using Sm1xxBlkScaledConfig = typename Base::Sm1xxBlkScaledConfig;
    using ElementA = typename Base::ElementA;
    using ElementB = typename Base::ElementB;
    using ElementSF = typename Base::ElementSF;
    using ArrayElementA = typename Base::ArrayElementA;
    using ArrayElementB = typename Base::ArrayElementB;
    using StrideA = typename Base::StrideA;
    using StrideB = typename Base::StrideB;
    using LayoutSFA = typename Base::LayoutSFA;
    using LayoutSFB = typename Base::LayoutSFB;
    using RuntimeDataTypeA = typename Base::RuntimeDataTypeA;
    using RuntimeDataTypeB = typename Base::RuntimeDataTypeB;
    using GmemTiledCopyA = typename Base::GmemTiledCopyA;
    using GmemTiledCopyB = typename Base::GmemTiledCopyB;

    static constexpr bool IsDynamicCluster = Base::IsDynamicCluster;
    static constexpr uint32_t ABTmaTransactionBytes = Base::ABTmaTransactionBytes;
    static constexpr uint32_t SFTransactionBytes = Base::SFTransactionBytes;

    static constexpr int LoRaK = 32;
    // A native SM103 K768 iteration is split into three 128-byte AB buffers.
    // One buffer represents K256 of FP4, exactly the bytes of K64 BF16.
    static constexpr int LoRaStorageK = 64;
    using LoRaMmaTileShape = decltype(make_shape(size<0>(TileShape{}), size<1>(TileShape{}), Int<LoRaStorageK>{}));

    static constexpr auto makeLoRaMma()
    {
        static_assert(size(AtomThrShapeMNK{}) == 1 || size(AtomThrShapeMNK{}) == 2,
            "rank-up supports one- or two-CTA MMA groups");
        if constexpr (size(AtomThrShapeMNK{}) == 2)
        {
            return cutlass::gemm::collective::detail::sm100_make_2sm_trivial_tiled_mma<cutlass::bfloat16_t,
                cutlass::bfloat16_t, float, LoRaMmaTileShape, ClusterShape, UMMA::Major::K, UMMA::Major::K>();
        }
        else
        {
            return cutlass::gemm::collective::detail::sm100_make_1sm_trivial_tiled_mma<cutlass::bfloat16_t,
                cutlass::bfloat16_t, float, LoRaMmaTileShape, ClusterShape, UMMA::Major::K, UMMA::Major::K>();
        }
    }

    using LoRaMma = decltype(makeLoRaMma());
    static_assert(size(typename LoRaMma::AtomThrID{}) == size(typename TiledMma::AtomThrID{}),
        "rank-up and residual CTA groups must match");

    using MmaShapeD_MK
        = decltype(partition_shape_A(LoRaMma{}, make_shape(size<0>(LoRaMmaTileShape{}), size<2>(LoRaMmaTileShape{}))));
    using MmaShapeL1_NK
        = decltype(partition_shape_B(LoRaMma{}, make_shape(size<1>(LoRaMmaTileShape{}), size<2>(LoRaMmaTileShape{}))));
    using BlockTileD_M = decltype(size<0, 0>(MmaShapeD_MK{}) * size<1>(MmaShapeD_MK{}));
    using BlockTileD_K = decltype(size<0, 1>(MmaShapeD_MK{}) * size<2>(MmaShapeD_MK{}));
    using BlockTileL1_N = decltype(size<0, 0>(MmaShapeL1_NK{}) * size<1>(MmaShapeL1_NK{}));
    using BlockTileL1_K = decltype(size<0, 1>(MmaShapeL1_NK{}) * size<2>(MmaShapeL1_NK{}));
    using SmemLayoutAtomD = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<UMMA::Major::K,
        cutlass::bfloat16_t, BlockTileD_M, BlockTileD_K>());
    using SmemLayoutAtomL1 = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<UMMA::Major::K,
        cutlass::bfloat16_t, BlockTileL1_N, BlockTileL1_K>());
    using SmemLayoutD = decltype(UMMA::tile_to_mma_shape(
        SmemLayoutAtomD{}, append(MmaShapeD_MK{}, Int<DispatchPolicy::LoadABPipelineStageCount>{})));
    using SmemLayoutL1 = decltype(UMMA::tile_to_mma_shape(
        SmemLayoutAtomL1{}, append(MmaShapeL1_NK{}, Int<DispatchPolicy::LoadABPipelineStageCount>{})));
    using StrideD = Stride<int64_t, _1, int64_t>;
    using StrideL1 = Stride<int64_t, _1, int64_t>;

    static constexpr uint32_t LoRaTmaBytes
        = cutlass::bits_to_bytes(
              size(AtomThrShapeMNK{}) * cosize(take<0, 3>(SmemLayoutD{})) * cute::sizeof_bits_v<cutlass::bfloat16_t>)
        + cutlass::bits_to_bytes(
            size(AtomThrShapeMNK{}) * cosize(take<0, 3>(SmemLayoutL1{})) * cute::sizeof_bits_v<cutlass::bfloat16_t>);
    static_assert(
        LoRaTmaBytes == ABTmaTransactionBytes, "rank-up D/L1 must exactly satisfy one native SM103 AB transaction");

    struct Arguments : BaseArguments
    {
        cutlass::bfloat16_t const* ptr_D{nullptr};
        StrideD dD{};
        cutlass::bfloat16_t const* ptr_L1{nullptr};
        StrideL1 dL1{};
    };

    struct Params : BaseParams
    {
        using ClusterLayout_VMNK = typename BaseParams::ClusterLayout_VMNK;
        using TMA_D = decltype(make_tma_atom_A_sm100<cutlass::bfloat16_t>(GmemTiledCopyA{},
            make_tensor(
                static_cast<cutlass::bfloat16_t const*>(nullptr), repeat_like(StrideD{}, int32_t(0)), StrideD{}),
            SmemLayoutD{}(_, _, _, Int<0>{}), LoRaMmaTileShape{}, LoRaMma{}, ClusterLayout_VMNK{}));
        using TMA_L1 = decltype(make_tma_atom_B_sm100<cutlass::bfloat16_t>(GmemTiledCopyB{},
            make_tensor(
                static_cast<cutlass::bfloat16_t const*>(nullptr), repeat_like(StrideL1{}, int32_t(0)), StrideL1{}),
            SmemLayoutL1{}(_, _, _, Int<0>{}), LoRaMmaTileShape{}, LoRaMma{}, ClusterLayout_VMNK{}));

        TMA_D tma_load_d;
        TMA_L1 tma_load_l1;
        TMA_D tma_load_d_fallback;
        TMA_L1 tma_load_l1_fallback;

        Params() = default;

        Params(
            BaseParams const& base, TMA_D const& d, TMA_L1 const& l1, TMA_D const& dFallback, TMA_L1 const& l1Fallback)
            : BaseParams(base)
            , tma_load_d(d)
            , tma_load_l1(l1)
            , tma_load_d_fallback(dFallback)
            , tma_load_l1_fallback(l1Fallback)
        {
        }
    };

    CUTLASS_DEVICE explicit Collective(Params const& params)
        : Base(static_cast<BaseParams const&>(params))
    {
        if constexpr (IsDynamicCluster)
        {
            dim3 const cluster = cute::cluster_shape();
            bool const fallback
                = cluster.x == params.cluster_shape_fallback.x && cluster.y == params.cluster_shape_fallback.y;
            observedTmaD = fallback ? &params.tma_load_d_fallback : &params.tma_load_d;
            observedTmaL1 = fallback ? &params.tma_load_l1_fallback : &params.tma_load_l1;
        }
        else
        {
            observedTmaD = &params.tma_load_d;
            observedTmaL1 = &params.tma_load_l1;
        }
    }

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(ProblemShape const& problemShape, Arguments const& args,
        void* workspace, cutlass::KernelHardwareInfo const& hardware = cutlass::KernelHardwareInfo{})
    {
        auto baseParams
            = Base::to_underlying_arguments(problemShape, static_cast<BaseArguments const&>(args), workspace, hardware);
        auto problemShapeMnkl = append<4>(problemShape, 1);
        auto [m, n, k, l] = problemShapeMnkl;
        (void) k;

        auto clusterShape = cutlass::detail::select_cluster_shape(ClusterShape{}, hardware.cluster_shape);
        auto clusterLayout = tiled_divide(make_layout(clusterShape), make_tile(typename TiledMma::AtomThrID{}));
        auto fallbackShape = cutlass::detail::select_cluster_shape(ClusterShape{}, hardware.cluster_shape_fallback);
        auto fallbackLayout = tiled_divide(make_layout(fallbackShape), make_tile(typename TiledMma::AtomThrID{}));
        Tensor tensorD = make_tensor(args.ptr_D, make_layout(make_shape(m, Int<LoRaK>{}, l), args.dD));
        Tensor tensorL1 = make_tensor(args.ptr_L1, make_layout(make_shape(n, Int<LoRaK>{}, l), args.dL1));

        typename Params::TMA_D tmaD = make_tma_atom_A_sm100<cutlass::bfloat16_t>(
            GmemTiledCopyA{}, tensorD, SmemLayoutD{}(_, _, _, Int<0>{}), LoRaMmaTileShape{}, LoRaMma{}, clusterLayout);
        typename Params::TMA_L1 tmaL1 = make_tma_atom_B_sm100<cutlass::bfloat16_t>(GmemTiledCopyB{}, tensorL1,
            SmemLayoutL1{}(_, _, _, Int<0>{}), LoRaMmaTileShape{}, LoRaMma{}, clusterLayout);
        typename Params::TMA_D tmaDFallback = make_tma_atom_A_sm100<cutlass::bfloat16_t>(
            GmemTiledCopyA{}, tensorD, SmemLayoutD{}(_, _, _, Int<0>{}), LoRaMmaTileShape{}, LoRaMma{}, fallbackLayout);
        typename Params::TMA_L1 tmaL1Fallback = make_tma_atom_B_sm100<cutlass::bfloat16_t>(GmemTiledCopyB{}, tensorL1,
            SmemLayoutL1{}(_, _, _, Int<0>{}), LoRaMmaTileShape{}, LoRaMma{}, fallbackLayout);
        return Params{baseParams, tmaD, tmaL1, tmaDFallback, tmaL1Fallback};
    }

    template <class ProblemShape>
    static bool can_implement(ProblemShape const& problemShape, Arguments const& args)
    {
        return Base::can_implement(problemShape, static_cast<BaseArguments const&>(args));
    }

    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& params)
    {
        Base::prefetch_tma_descriptors(static_cast<BaseParams const&>(params));
        if constexpr (IsDynamicCluster)
        {
            dim3 const cluster = cute::cluster_shape();
            bool const fallback
                = cluster.x == params.cluster_shape_fallback.x && cluster.y == params.cluster_shape_fallback.y;
            auto const& d = fallback ? params.tma_load_d_fallback : params.tma_load_d;
            auto const& l1 = fallback ? params.tma_load_l1_fallback : params.tma_load_l1;
            cute::prefetch_tma_descriptor(d.get_tma_descriptor());
            cute::prefetch_tma_descriptor(l1.get_tma_descriptor());
        }
        else
        {
            cute::prefetch_tma_descriptor(params.tma_load_d.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_load_l1.get_tma_descriptor());
        }
    }

    template <class ProblemShape>
    CUTLASS_DEVICE auto load_ab_init(
        ProblemShape const& problemShape, Params const& params, TensorStorage& sharedTensors) const
    {
        auto baseInputs = Base::load_ab_init(problemShape, static_cast<BaseParams const&>(params), sharedTensors);
        auto [m, n, k, l] = problemShape;
        (void) k;
        Tensor tensorD = observedTmaD->get_tma_tensor(make_shape(m, Int<LoRaK>{}, l));
        Tensor tensorL1 = observedTmaL1->get_tma_tensor(make_shape(n, Int<LoRaK>{}, l));
        Tensor tiledD = local_tile(tensorD, LoRaMmaTileShape{}, make_coord(_, _, _), Step<_1, Underscore, _1>{});
        Tensor tiledL1 = local_tile(tensorL1, LoRaMmaTileShape{}, make_coord(_, _, _), Step<Underscore, _1, _1>{});
        auto ctaMma = LoRaMma{}.get_slice(blockIdx.x % size(typename LoRaMma::AtomThrID{}));
        Tensor partitionedD = ctaMma.partition_A(tiledD);
        Tensor partitionedL1 = ctaMma.partition_B(tiledL1);
        Tensor sharedD
            = make_tensor(recast_ptr<cutlass::bfloat16_t>(make_smem_ptr(sharedTensors.smem_A.begin())), SmemLayoutD{});
        Tensor sharedL1
            = make_tensor(recast_ptr<cutlass::bfloat16_t>(make_smem_ptr(sharedTensors.smem_B.begin())), SmemLayoutL1{});

        Layout ctaLayout = make_layout(cutlass::detail::select_cluster_shape(ClusterShape{}, cute::cluster_shape()));
        Layout ctaLayoutVmnk = tiled_divide(ctaLayout, make_tile(typename TiledMma::AtomThrID{}));
        auto ctaCoord = ctaLayoutVmnk.get_flat_coord(cute::block_rank_in_cluster());
        auto [globalD, smemD] = tma_partition(*observedTmaD, get<2>(ctaCoord), make_layout(size<2>(ctaLayoutVmnk)),
            group_modes<0, 3>(sharedD), group_modes<0, 3>(partitionedD));
        auto [globalL1, smemL1] = tma_partition(*observedTmaL1, get<1>(ctaCoord), make_layout(size<1>(ctaLayoutVmnk)),
            group_modes<0, 3>(sharedL1), group_modes<0, 3>(partitionedL1));
        uint16_t const maskD = create_tma_multicast_mask<2>(ctaLayoutVmnk, ctaCoord);
        uint16_t const maskL1 = create_tma_multicast_mask<1>(ctaLayoutVmnk, ctaCoord);

        return cute::make_tuple(get<0>(baseInputs), get<1>(baseInputs), get<2>(baseInputs), get<3>(baseInputs),
            get<4>(baseInputs), get<5>(baseInputs), get<6>(baseInputs), get<7>(baseInputs), globalD, smemD, globalL1,
            smemL1, maskD, maskL1);
    }

    template <class LoadInputs, class TileCoord, class KTileIterator>
    CUTLASS_DEVICE auto load_ab(Params const& params, MainloopABPipeline pipeline,
        MainloopABPipelineState producerState, LoadInputs const& loadInputs, TileCoord const& tileCoord,
        KTileIterator kTileIterator, int kTileCount, int prefetchKTileCount = 0)
    {
        int const startK = *kTileIterator;
        auto baseInputs = cute::make_tuple(get<0>(loadInputs), get<1>(loadInputs), get<2>(loadInputs),
            get<3>(loadInputs), get<4>(loadInputs), get<5>(loadInputs), get<6>(loadInputs), get<7>(loadInputs));
        auto result = Base::load_ab(static_cast<BaseParams const&>(params), pipeline, producerState, baseInputs,
            tileCoord, kTileIterator, kTileCount, prefetchKTileCount);
        producerState = get<0>(result);

        // The kernel calls load_ab twice. All supported PersistentScheduler
        // launches start a complete output tile at K tile zero, so startK != 0
        // identifies the second call and appends exactly one rank-up stage.
        if (startK != 0)
        {
            auto globalD = get<8>(loadInputs);
            auto smemD = get<9>(loadInputs);
            auto globalL1 = get<10>(loadInputs);
            auto smemL1 = get<11>(loadInputs);
            uint16_t const maskD = get<12>(loadInputs);
            uint16_t const maskL1 = get<13>(loadInputs);
            Tensor tileD = globalD(_, get<0>(tileCoord) / size(typename TiledMma::AtomThrID{}), _, get<3>(tileCoord));
            Tensor tileL1 = globalL1(_, get<1>(tileCoord), _, get<3>(tileCoord));
            auto token = pipeline.producer_try_acquire(producerState);
            pipeline.producer_acquire(producerState, token);
            using Barrier = typename MainloopABPipeline::ProducerBarrierType;
            Barrier* barrier = pipeline.producer_get_barrier(producerState);
            int const stage = producerState.index();
            ++producerState;
            if (cute::elect_one_sync())
            {
                copy(observedTmaD->with(*barrier, maskD), tileD(_, Int<0>{}), smemD(_, stage));
                copy(observedTmaL1->with(*barrier, maskL1), tileL1(_, Int<0>{}), smemL1(_, stage));
            }
        }
        return cute::make_tuple(producerState, get<1>(result));
    }

    CUTLASS_DEVICE auto mma_init(Params const& params, TensorStorage& sharedTensors, uint32_t tmemOffset) const
    {
        auto baseInputs = Base::mma_init(static_cast<BaseParams const&>(params), sharedTensors, tmemOffset);
        Tensor sharedD
            = make_tensor(recast_ptr<cutlass::bfloat16_t>(make_smem_ptr(sharedTensors.smem_A.begin())), SmemLayoutD{});
        Tensor sharedL1
            = make_tensor(recast_ptr<cutlass::bfloat16_t>(make_smem_ptr(sharedTensors.smem_B.begin())), SmemLayoutL1{});
        Tensor fragmentD = LoRaMma::make_fragment_A(sharedD);
        Tensor fragmentL1 = LoRaMma::make_fragment_B(sharedL1);
        return cute::make_tuple(get<0>(baseInputs), get<1>(baseInputs), get<2>(baseInputs), get<3>(baseInputs),
            get<4>(baseInputs), get<5>(baseInputs), get<6>(baseInputs), get<7>(baseInputs), get<8>(baseInputs),
            get<9>(baseInputs), get<10>(baseInputs), get<11>(baseInputs), get<12>(baseInputs), fragmentD, fragmentL1);
    }

    template <class Pipelines, class PipelineStates, class Accumulator, class MmaInputs, class TileCoord>
    CUTLASS_DEVICE auto mma(Pipelines pipelines, PipelineStates pipelineStates, Accumulator& accumulator,
        MmaInputs const& mmaInputs, TileCoord tileCoord, int kTileCount)
    {
        auto baseInputs = cute::make_tuple(get<0>(mmaInputs), get<1>(mmaInputs), get<2>(mmaInputs), get<3>(mmaInputs),
            get<4>(mmaInputs), get<5>(mmaInputs), get<6>(mmaInputs), get<7>(mmaInputs), get<8>(mmaInputs),
            get<9>(mmaInputs), get<10>(mmaInputs), get<11>(mmaInputs), get<12>(mmaInputs));
        auto states = Base::mma(pipelines, pipelineStates, accumulator, baseInputs, tileCoord, kTileCount);
        auto abState = get<0>(states);
        auto pipeline = get<0>(pipelines);
        auto token = pipeline.consumer_try_wait(abState);
        pipeline.consumer_wait(abState, token);
        int const stage = abState.index();

        auto loraMma = LoRaMma{};
        loraMma.accumulate_ = UMMA::ScaleOut::One;
        auto fragmentD = get<13>(mmaInputs);
        auto fragmentL1 = get<14>(mmaInputs);
        constexpr int AtomK = size<2>(typename LoRaMma::AtomShape_MNK{});
        static_assert(LoRaK % AtomK == 0);
        CUTLASS_PRAGMA_UNROLL
        for (int kBlock = 0; kBlock < LoRaK / AtomK; ++kBlock)
        {
            cute::gemm(loraMma, fragmentD(_, _, kBlock, stage), fragmentL1(_, _, kBlock, stage), accumulator);
        }
        pipeline.consumer_release(abState);
        ++abState;
        return cute::make_tuple(abState, get<1>(states));
    }

private:
    typename Params::TMA_D const* observedTmaD{nullptr};
    typename Params::TMA_L1 const* observedTmaL1{nullptr};
};

} // namespace sm103K768Fused
