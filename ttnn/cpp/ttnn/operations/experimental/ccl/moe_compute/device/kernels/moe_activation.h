// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Expert activation on the packer's SFPU over DEST: dst 0 = act(W0 x) * (W1 x) for the first (W0, W1) pair, dst 2
// for the second (dst 1 and 3 hold W1 x). Shared by the ring kernel (compute.cpp) and the expert rows kernel.
// SITU (Blackhole only) is the fused binary SFPU op of ckernel_sfpu_situ_glu.h, its betas from named compile-time args.
#pragma once

#include "../hostdevcommon/config.hpp"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

// Need these headers for running SFPU on PACK thread
#ifdef TRISC_PACK
#include "ckernel_sfpu_exp.h"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/moe_gpt/device/kernels/swiglu_sfpu.h"
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_binary.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "ckernel_sfpu_gelu.h"
#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)
#include "ckernel_sfpu_situ_glu.h"
#endif
#endif

#if MOE_EXPERT_SCALES && defined(TRISC_PACK)
namespace ckernel::sfpu {
// calculate_situ_glu with FP32 DEST, a factor on both of its inputs and one on its result (FP32 bits).
template <int ITERATIONS, class Config>
inline void calculate_situ_glu_scaled(
    const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx, const uint in_bits, const uint out_bits) {
    constexpr uint dst_tile_size = 32;  // rows per tile in SFPU addressing
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size] * Converter::as_float(in_bits);
        const sfpi::vFloat situ_a =
            _sfpu_softcap_(gate, Config::beta_gate, 1.0f / Config::beta_gate) * _situ_glu_sigmoid_<true>(gate);
        const sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size] * Converter::as_float(in_bits);
        const sfpi::vFloat result = situ_a * _sfpu_softcap_(up, Config::beta_up, 1.0f / Config::beta_up);
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = result * Converter::as_float(out_bits);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace moe_activation {

// Note GELU gets init'd at each iteration in its PackActivation specialization
template <ttnn::experimental::prim::detail::MoEActivationFunction activation>
inline void pack_init_activation() {};

template <>
inline void pack_init_activation<ttnn::experimental::prim::detail::MoEActivationFunction::SWIGLU>() {
    PACK((llk_math_eltwise_binary_sfpu_swiglu_init()));
};

template <>
inline void pack_init_activation<ttnn::experimental::prim::detail::MoEActivationFunction::CLAMPED_SILU>() {
    PACK((llk_math_eltwise_binary_sfpu_swiglu_init()));
};

template <>
inline void pack_init_activation<ttnn::experimental::prim::detail::MoEActivationFunction::SILU>() {
    PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (true /*APPROXIMATE*/)));
};

#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)
template <>
inline void pack_init_activation<ttnn::experimental::prim::detail::MoEActivationFunction::SITU>() {
    PACK((SFPU_BINARY_INIT_FN_NO_ARGS(situ_glu, sfpu::situ_glu_init)));
};
#endif

// kPairs = 1: only the first pair holds data -- the half block-column of a ring core with an odd gate/up column count.
template <ttnn::experimental::prim::detail::MoEActivationFunction activation, uint32_t kPairs>
struct PackActivation {
    static inline void compute() {}
};

template <uint32_t kPairs>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::SILU, kPairs> {
    static inline void compute() {
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_silu,
            (DST_ACCUM_MODE, 8 /*ITERATIONS*/),
            0 /*DST_IDX*/,
            ::ckernel::VectorMode::RC));
        if constexpr (kPairs == 2) {
            PACK(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_silu,
                (DST_ACCUM_MODE, 8 /*ITERATIONS*/),
                2 /*DST_IDX*/,
                ::ckernel::VectorMode::RC));
        }

        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
            0 /*DST_IN0*/,
            1 /*DST_IN1*/,
            0 /*DST_OUT*/,
            ::ckernel::VectorMode::RC)));
        if constexpr (kPairs == 2) {
            PACK((SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_sfpu_binary,
                (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
                2 /*DST_IN0*/,
                3 /*DST_IN1*/,
                2 /*DST_OUT*/,
                ::ckernel::VectorMode::RC)));
        }
    }
};

template <uint32_t kPairs>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::SWIGLU, kPairs> {
    static inline void compute() {
        PACK((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE>(0, 1, 0)));
        if constexpr (kPairs == 2) {
            PACK((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE>(2, 3, 2)));
        }
    }
};

// silu(min(gate, limit)) * clamp(up, -limit, limit)
struct ClampedSiluConfig {
    static constexpr float alpha = 1.0f;
    static constexpr float clamp_limit =
        __builtin_bit_cast(float, get_named_compile_time_arg_val("activation_limit_bits"));
};

template <uint32_t kPairs>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::CLAMPED_SILU, kPairs> {
    static inline void compute() {
        PACK((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE, ClampedSiluConfig, /*AddUpBias=*/false>(0, 1, 0)));
        if constexpr (kPairs == 2) {
            PACK(
                (llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE, ClampedSiluConfig, /*AddUpBias=*/false>(2, 3, 2)));
        }
    }
};

#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)
// beta_gate * tanh(gate / beta_gate) * sigmoid(gate) * beta_up * tanh(up / beta_up)
struct MoeSituConfig {
    static constexpr float beta_gate = __builtin_bit_cast(float, get_named_compile_time_arg_val("situ_beta_bits"));
    static constexpr float beta_up = __builtin_bit_cast(float, get_named_compile_time_arg_val("situ_linear_beta_bits"));
};

template <uint32_t kPairs>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::SITU, kPairs> {
    static inline void compute() {
        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_situ_glu,
            (DST_ACCUM_MODE, 8 /*ITERATIONS*/, MoeSituConfig),
            0 /*DST_IN0*/,
            1 /*DST_IN1*/,
            0 /*DST_OUT*/,
            ::ckernel::VectorMode::RC)));
        if constexpr (kPairs == 2) {
            PACK((SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_situ_glu,
                (DST_ACCUM_MODE, 8 /*ITERATIONS*/, MoeSituConfig),
                2 /*DST_IN0*/,
                3 /*DST_IN1*/,
                2 /*DST_OUT*/,
                ::ckernel::VectorMode::RC)));
        }
    }
#if MOE_EXPERT_SCALES
    // expert_scales: the factor of gate and up before the activation, that of the result after it
    static inline void compute_scaled([[maybe_unused]] uint32_t in_bits, [[maybe_unused]] uint32_t out_bits) {
        static_assert(DST_ACCUM_MODE, "expert_scales needs FP32 DEST");
        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_situ_glu_scaled,
            (8 /*ITERATIONS*/, MoeSituConfig),
            0 /*DST_IN0*/,
            1 /*DST_IN1*/,
            0 /*DST_OUT*/,
            ::ckernel::VectorMode::RC,
            in_bits,
            out_bits)));
        if constexpr (kPairs == 2) {
            PACK((SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_situ_glu_scaled,
                (8 /*ITERATIONS*/, MoeSituConfig),
                2 /*DST_IN0*/,
                3 /*DST_IN1*/,
                2 /*DST_OUT*/,
                ::ckernel::VectorMode::RC,
                in_bits,
                out_bits)));
        }
    }
#endif
};
#endif

template <uint32_t kPairs>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::GELU, kPairs> {
    static inline void compute() {
        // The binary MUL below clobbers the GELU LUT, so re-init it on every call.
        PACK((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu>(ckernel::sfpu::gelu_init<true, DST_ACCUM_MODE>)));
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_gelu,
            (true /*APPROXIMATE*/, DST_ACCUM_MODE, 8 /*ITERATIONS*/),
            0 /*DST_IDX*/,
            ::ckernel::VectorMode::RC));
        if constexpr (kPairs == 2) {
            PACK(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_gelu,
                (true /*APPROXIMATE*/, DST_ACCUM_MODE, 8 /*ITERATIONS*/),
                2 /*DST_IDX*/,
                ::ckernel::VectorMode::RC));
        }

        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
            0 /*DST_IN0*/,
            1 /*DST_IN1*/,
            0 /*DST_OUT*/,
            ::ckernel::VectorMode::RC)));
        if constexpr (kPairs == 2) {
            PACK((SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_sfpu_binary,
                (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
                2 /*DST_IN0*/,
                3 /*DST_IN1*/,
                2 /*DST_OUT*/,
                ::ckernel::VectorMode::RC)));
        }
    }
};

}  // namespace moe_activation
