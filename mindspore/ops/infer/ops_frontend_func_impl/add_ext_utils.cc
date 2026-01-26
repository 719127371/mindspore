/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#include "infer/ops_frontend_func_impl/add_ext_utils.h"
#include <complex>
#include <type_traits>
#include "base/bfloat16.h"
#include "base/float16.h"
#include "ops_utils/op_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
namespace {
template <typename T>
struct IsStdComplex : std::false_type {};
template <typename T>
struct IsStdComplex<std::complex<T>> : std::true_type {};

template <typename OutT, typename InT>
inline OutT CastToOut(const InT &value) {
  if constexpr (std::is_same_v<OutT, std::complex<float>>) {
    using R = typename OutT::value_type;  // float
    if constexpr (std::is_same_v<InT, std::complex<float>>) {
      return value;
    } else if constexpr (std::is_same_v<InT, std::complex<double>>) {
      return OutT(static_cast<R>(value.real()), static_cast<R>(value.imag()));
    } else {
      return OutT(static_cast<R>(value), static_cast<R>(0));
    }
  } else if constexpr (std::is_same_v<OutT, std::complex<double>>) {
    using R = typename OutT::value_type;  // double
    if constexpr (std::is_same_v<InT, std::complex<float>>) {
      return OutT(static_cast<R>(value.real()), static_cast<R>(value.imag()));
    } else if constexpr (std::is_same_v<InT, std::complex<double>>) {
      return OutT(static_cast<R>(value.real()), static_cast<R>(value.imag()));
    } else {
      return OutT(static_cast<R>(value), static_cast<R>(0));
    }
  } else {
    if constexpr (IsStdComplex<InT>::value) {
      return static_cast<OutT>(value.real());
    } else {
      return static_cast<OutT>(value);
    }
  }
}

template <typename OutT, typename In1T, typename In2T, typename AlphaT>
inline void ImplAddExtCast(const void *x1, const void *x2, bool input_is_scalar, bool other_is_scalar,
                           const AlphaT &alpha, void *result, size_t size) {
  MS_EXCEPTION_IF_NULL(x1);
  MS_EXCEPTION_IF_NULL(x2);
  MS_EXCEPTION_IF_NULL(result);
  const In1T *x1_data = static_cast<const In1T *>(x1);
  const In2T *x2_data = static_cast<const In2T *>(x2);
  auto result_data = static_cast<OutT *>(result);
  const auto a = CastToOut<OutT>(alpha);
  for (size_t i = 0; i < size; ++i) {
    const auto v1 = CastToOut<OutT>(x1_data[input_is_scalar ? 0 : i]);
    const auto v2 = CastToOut<OutT>(x2_data[other_is_scalar ? 0 : i]);
    result_data[i] = v1 + v2 * a;
  }
}

template <typename OutT, typename In1T, typename AlphaT>
inline void DispatchOtherByType(const void *input, const void *other, TypeId other_type, bool input_is_scalar,
                                bool other_is_scalar, const AlphaT &alpha, void *result, size_t size) {
#define DISPATCH_BY_OTHER_TYPE(OtherT) \
  ImplAddExtCast<OutT, In1T, OtherT, AlphaT>(input, other, input_is_scalar, other_is_scalar, alpha, result, size)
  switch (other_type) {
    case kNumberTypeBool:
      return DISPATCH_BY_OTHER_TYPE(bool);
    case kNumberTypeInt8:
      return DISPATCH_BY_OTHER_TYPE(int8_t);
    case kNumberTypeInt16:
      return DISPATCH_BY_OTHER_TYPE(int16_t);
    case kNumberTypeInt32:
      return DISPATCH_BY_OTHER_TYPE(int32_t);
    case kNumberTypeInt64:
      return DISPATCH_BY_OTHER_TYPE(int64_t);
    case kNumberTypeUInt8:
      return DISPATCH_BY_OTHER_TYPE(uint8_t);
    case kNumberTypeUInt16:
      return DISPATCH_BY_OTHER_TYPE(uint16_t);
    case kNumberTypeUInt32:
      return DISPATCH_BY_OTHER_TYPE(uint32_t);
    case kNumberTypeUInt64:
      return DISPATCH_BY_OTHER_TYPE(uint64_t);
    case kNumberTypeFloat16:
      return DISPATCH_BY_OTHER_TYPE(float16);
    case kNumberTypeBFloat16:
      return DISPATCH_BY_OTHER_TYPE(bfloat16);
    case kNumberTypeFloat32:
      return DISPATCH_BY_OTHER_TYPE(float);
    case kNumberTypeFloat64:
      return DISPATCH_BY_OTHER_TYPE(double);
    case kNumberTypeComplex64:
      return DISPATCH_BY_OTHER_TYPE(std::complex<float>);
    case kNumberTypeComplex128:
      return DISPATCH_BY_OTHER_TYPE(std::complex<double>);
    default:
      return;
  }
#undef DISPATCH_BY_OTHER_TYPE
}

template <typename OutT, typename AlphaT>
inline void DispatchInputByType(const void *input, TypeId input_type, const void *other, TypeId other_type,
                                bool input_is_scalar, bool other_is_scalar, const AlphaT &alpha, void *result,
                                size_t size) {
#define DISPATCH_BY_INPUT_TYPE(InputT)                                                                                 \
  DispatchOtherByType<OutT, InputT, AlphaT>(input, other, other_type, input_is_scalar, other_is_scalar, alpha, result, \
                                            size)
  switch (input_type) {
    case kNumberTypeBool:
      return DISPATCH_BY_INPUT_TYPE(bool);
    case kNumberTypeInt8:
      return DISPATCH_BY_INPUT_TYPE(int8_t);
    case kNumberTypeInt16:
      return DISPATCH_BY_INPUT_TYPE(int16_t);
    case kNumberTypeInt32:
      return DISPATCH_BY_INPUT_TYPE(int32_t);
    case kNumberTypeInt64:
      return DISPATCH_BY_INPUT_TYPE(int64_t);
    case kNumberTypeUInt8:
      return DISPATCH_BY_INPUT_TYPE(uint8_t);
    case kNumberTypeUInt16:
      return DISPATCH_BY_INPUT_TYPE(uint16_t);
    case kNumberTypeUInt32:
      return DISPATCH_BY_INPUT_TYPE(uint32_t);
    case kNumberTypeUInt64:
      return DISPATCH_BY_INPUT_TYPE(uint64_t);
    case kNumberTypeFloat16:
      return DISPATCH_BY_INPUT_TYPE(float16);
    case kNumberTypeBFloat16:
      return DISPATCH_BY_INPUT_TYPE(bfloat16);
    case kNumberTypeFloat32:
      return DISPATCH_BY_INPUT_TYPE(float);
    case kNumberTypeFloat64:
      return DISPATCH_BY_INPUT_TYPE(double);
    case kNumberTypeComplex64:
      return DISPATCH_BY_INPUT_TYPE(std::complex<float>);
    case kNumberTypeComplex128:
      return DISPATCH_BY_INPUT_TYPE(std::complex<double>);
    default:
      return;
  }
#undef DISPATCH_BY_INPUT_TYPE
}

template <typename AlphaT>
inline void DispatchPromoteTypeByInputOtherAlphaImpl(TypeId promote_type, const void *input, TypeId input_type,
                                                     const void *other, TypeId other_type, bool input_is_scalar,
                                                     bool other_is_scalar, const AlphaT &alpha, void *result,
                                                     size_t size) {
#define DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(PROMOTE_TYPE, ALPHA_TYPE)                                   \
  DispatchInputByType<PROMOTE_TYPE, ALPHA_TYPE>(input, input_type, other, other_type, input_is_scalar, \
                                                other_is_scalar, alpha, result, size)
  switch (promote_type) {
    case kNumberTypeBool:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(bool, AlphaT);
    case kNumberTypeInt8:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(int8_t, AlphaT);
    case kNumberTypeInt16:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(int16_t, AlphaT);
    case kNumberTypeInt32:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(int32_t, AlphaT);
    case kNumberTypeInt64:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(int64_t, AlphaT);
    case kNumberTypeUInt8:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(uint8_t, AlphaT);
    case kNumberTypeUInt16:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(uint16_t, AlphaT);
    case kNumberTypeUInt32:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(uint32_t, AlphaT);
    case kNumberTypeUInt64:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(uint64_t, AlphaT);
    case kNumberTypeFloat16:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(float16, AlphaT);
    case kNumberTypeBFloat16:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(bfloat16, AlphaT);
    case kNumberTypeFloat32:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(float, AlphaT);
    case kNumberTypeFloat64:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(double, AlphaT);
    case kNumberTypeComplex64:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(std::complex<float>, AlphaT);
    case kNumberTypeComplex128:
      return DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA(std::complex<double>, AlphaT);
    default:
      return;
  }
#undef DISPATCH_BY_PROMOTE_TYPE_AND_ALPHA
}
}  // namespace

void DispatchPromoteTypeByInputOtherAlpha(TypeId promote_type, const void *input, TypeId input_type, const void *other,
                                          TypeId other_type, bool input_is_scalar, bool other_is_scalar,
                                          const void *alpha, TypeId alpha_type, void *result, size_t size) {
  MS_EXCEPTION_IF_NULL(alpha);
  switch (alpha_type) {
    case kNumberTypeBool:
      return DispatchPromoteTypeByInputOtherAlphaImpl(promote_type, input, input_type, other, other_type,
                                                      input_is_scalar, other_is_scalar,
                                                      *static_cast<const bool *>(alpha), result, size);
    case kNumberTypeInt64:
      return DispatchPromoteTypeByInputOtherAlphaImpl(promote_type, input, input_type, other, other_type,
                                                      input_is_scalar, other_is_scalar,
                                                      *static_cast<const int64_t *>(alpha), result, size);
    case kNumberTypeFloat32:
      return DispatchPromoteTypeByInputOtherAlphaImpl(promote_type, input, input_type, other, other_type,
                                                      input_is_scalar, other_is_scalar,
                                                      *static_cast<const float *>(alpha), result, size);
    case kNumberTypeFloat64:
      return DispatchPromoteTypeByInputOtherAlphaImpl(promote_type, input, input_type, other, other_type,
                                                      input_is_scalar, other_is_scalar,
                                                      *static_cast<const double *>(alpha), result, size);
    default:
      MS_LOG(DEBUG) << "Unsupported alpha_type for add_ext_frontend dispatcher: " << TypeIdToString(alpha_type);
      return;
  }
}
}  // namespace ops
}  // namespace mindspore
