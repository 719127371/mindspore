/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "kernel/gpu/cuda_impl/cuda_ops/binary_ops_impl.cuh"
#include "kernel/gpu/cuda_impl/cuda_ops/binary_common.cuh"
#include "kernel/gpu/cuda_impl/cuda_ops/binary_pub_impl.cuh"
#include <type_traits>

template <typename T>
using Complex = mindspore::utils::Complex<T>;

// C++14-friendly casting helpers (avoid C++17 `if constexpr` and `std::is_same_v`).
// Only the matching specialization is instantiated, so we can safely call half intrinsics.
template <typename OutT>
struct CastOutHelper {
  template <typename V>
  __device__ __forceinline__ static OutT Cast(const V &v) {
    return static_cast<OutT>(v);
  }
};

template <>
struct CastOutHelper<half> {
  __device__ __forceinline__ static half Cast(const half &v) { return v; }
  template <typename V>
  __device__ __forceinline__ static half Cast(const V &v) {
    // Avoid direct int64_t -> __half constructor ambiguity: go through float then __float2half.
    return __float2half(static_cast<float>(v));
  }
};

template <>
struct CastOutHelper<float> {
  __device__ __forceinline__ static float Cast(const half &v) { return __half2float(v); }
  template <typename V>
  __device__ __forceinline__ static float Cast(const V &v) {
    return static_cast<float>(v);
  }
};

template <>
struct CastOutHelper<double> {
  __device__ __forceinline__ static double Cast(const half &v) { return static_cast<double>(__half2float(v)); }
  template <typename V>
  __device__ __forceinline__ static double Cast(const V &v) {
    return static_cast<double>(v);
  }
};

template <>
struct CastOutHelper<Complex<float>> {
  __device__ __forceinline__ static Complex<float> Cast(const Complex<float> &v) { return v; }
  __device__ __forceinline__ static Complex<float> Cast(const Complex<double> &v) {
    return Complex<float>(static_cast<float>(v.real()), static_cast<float>(v.imag()));
  }
  __device__ __forceinline__ static Complex<float> Cast(const half &v) { return Complex<float>(__half2float(v), 0.0f); }
  template <typename V>
  __device__ __forceinline__ static Complex<float> Cast(const V &v) {
    return Complex<float>(static_cast<float>(v), 0.0f);
  }
};

template <>
struct CastOutHelper<Complex<double>> {
  __device__ __forceinline__ static Complex<double> Cast(const Complex<double> &v) { return v; }
  __device__ __forceinline__ static Complex<double> Cast(const Complex<float> &v) {
    return Complex<double>(static_cast<double>(v.real()), static_cast<double>(v.imag()));
  }
  __device__ __forceinline__ static Complex<double> Cast(const half &v) {
    return Complex<double>(static_cast<double>(__half2float(v)), 0.0);
  }
  template <typename V>
  __device__ __forceinline__ static Complex<double> Cast(const V &v) {
    return Complex<double>(static_cast<double>(v), 0.0);
  }
};

template <>
struct BinaryExtFunc<BinaryOpType::kAddExt, half, half, float, half> {
  __device__ __host__ __forceinline__ BinaryExtFunc() {}
  __device__ __forceinline__ half operator()(half val0, half val1, float alpha) const {
    return val0 + val1 * __float2half(alpha);
  }
};

template <>
struct BinaryExtFunc<BinaryOpType::kAddExt, half, half, int64_t, half> {
  __device__ __host__ __forceinline__ BinaryExtFunc() {}
  __device__ __forceinline__ half operator()(half val0, half val1, int64_t alpha) const {
    return val0 + val1 * __ll2half_rn(alpha);
  }
};

template <typename In0_t, typename In1_t, typename In2_t, typename Out_t>
struct BinaryExtFunc<BinaryOpType::kAddExt, In0_t, In1_t, In2_t, Out_t> {
  __device__ __host__ __forceinline__ BinaryExtFunc() {}
  __device__ __forceinline__ Out_t operator()(In0_t val0, In1_t val1, In2_t alpha) const {
    // Compute in output dtype to make mixed precision numerically correct.
    // Note: half -> float/double needs explicit conversion to avoid ambiguity.
    const Out_t x = CastOutHelper<Out_t>::Cast(val0);
    const Out_t y = CastOutHelper<Out_t>::Cast(val1);
    const Out_t a = CastOutHelper<Out_t>::Cast(alpha);
    return x + y * a;
  }
};
REGISTER_BINARY_OP_CUDA_FUNC_TYPE_EXT(BinaryOpType::kAddExt);
REGISTER_BINARY_OP_CUDA_FUNC_TYPE_EXT_TEMPLATE(BinaryOpType::kAddExt, bool, bool);
REGISTER_BINARY_OP_CUDA_FUNC_TYPE_EXT_MIX(BinaryOpType::kAddExt);
