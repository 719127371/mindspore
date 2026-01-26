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

#include "kernel/cpu/native/arithmetic_ext_cpu_kernel.h"
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <typeinfo>
#include <type_traits>
#include <complex>
#include <unordered_map>
#include <utility>
#include "primitive/nn_optimizer_ops.h"
#include "primitive/math_ops.h"
#include "kernel/cpu/nnacl/fp32/arithmetic_fp32.h"
#include "kernel/cpu/nnacl/fp32/mul_fp32.h"
#include "kernel/cpu/nnacl/fp32/power_fp32.h"
#include "kernel/cpu/nnacl/fp32/sub_fp32.h"
#include "kernel/cpu/nnacl/fp32/add_fp32.h"
#include "Eigen/Eigen"

namespace mindspore {
namespace kernel {
namespace arithmetic_ext_cpu {
namespace {
constexpr float kMaxSubSerialSize = 10000.0;
constexpr float kMaxPowSerialSize = 700.0;
constexpr auto kAddExt = "AddExt";
constexpr auto kSubExt = "SubExt";

// Cast input value to output dtype `OutT`.
// Special handling is required for complex outputs, because `std::complex<float/double>` does NOT accept
// MindSpore's float16/bfloat16 as a direct constructor argument.
template <typename OutT, typename InT>
inline OutT CastToOut(const InT &value) {
  if constexpr (std::is_same_v<OutT, complex64>) {
    using R = typename OutT::value_type;  // float
    if constexpr (std::is_same_v<InT, complex64>) {
      return value;
    } else if constexpr (std::is_same_v<InT, complex128>) {
      return OutT(static_cast<R>(value.real()), static_cast<R>(value.imag()));
    } else {
      return OutT(static_cast<R>(value), static_cast<R>(0));
    }
  } else if constexpr (std::is_same_v<OutT, complex128>) {
    using R = typename OutT::value_type;  // double
    if constexpr (std::is_same_v<InT, complex64>) {
      return OutT(static_cast<R>(value.real()), static_cast<R>(value.imag()));
    } else if constexpr (std::is_same_v<InT, complex128>) {
      return OutT(static_cast<R>(value.real()), static_cast<R>(value.imag()));
    } else {
      return OutT(static_cast<R>(value), static_cast<R>(0));
    }
  } else {
    return static_cast<OutT>(value);
  }
}

template <typename T, typename S, typename T1 = T, typename T2 = T>
// T : output dtype
// S : alpha dtype
// T1: input1 dtype (default to output dtype)
// T2: input2 dtype (default to output dtype)
class ArithmeticExtCpuTypeFunc : public CpuKernelFunc {
 public:
  ~ArithmeticExtCpuTypeFunc() override = default;
  ArithmeticExtCpuTypeFunc() = default;

  int Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override {
    input_shape1_ = inputs[kIndex0]->GetShapeVector();
    input_shape2_ = inputs[kIndex1]->GetShapeVector();
    input_shape3_ = inputs[kIndex2]->GetShapeVector();
    output_shape_ = outputs[kIndex0]->GetShapeVector();
    if (output_shape_.empty()) {
      (void)output_shape_.insert(output_shape_.begin(), 1);
    }
    output_size_ = SizeOf(output_shape_);
    op_para_.in_elements_num0_ = SizeToLong(SizeOf(input_shape1_));
    op_para_.in_elements_num1_ = SizeToLong(SizeOf(input_shape2_));
    size_t l = input_shape1_.size();
    if (l < output_shape_.size()) {
      for (size_t i = 0; i < output_shape_.size() - l; ++i) {
        (void)input_shape1_.insert(input_shape1_.begin(), 1);
      }
    }
    l = input_shape2_.size();
    if (l < output_shape_.size()) {
      for (size_t i = 0; i < output_shape_.size() - l; ++i) {
        (void)input_shape2_.insert(input_shape2_.begin(), 1);
      }
    }
    input_element_num1_.clear();
    CPUKernelUtils::GetElementNumEveryDim(input_shape1_, &input_element_num1_);
    input_element_num2_.clear();
    CPUKernelUtils::GetElementNumEveryDim(input_shape2_, &input_element_num2_);
    output_element_num_.clear();
    CPUKernelUtils::GetElementNumEveryDim(output_shape_, &output_element_num_);
    is_init_broadcast_ = false;
    return KRET_OK;
  }

  void InitFunc(const PrimitivePtr &primitive, const std::vector<KernelTensor *> &inputs,
                const std::vector<KernelTensor *> &outputs) override {
    kernel_name_ = primitive->name();
    InitComputeFunc();
  }

  void AddExt(const T1 *input1, const T2 *input2, const S *alpha, T *out);
  void SubExt(const T1 *input1, const T2 *input2, const S *alpha, T *out);

  bool RunFunc(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
               const std::vector<KernelTensor *> &outputs) override {
    const auto *input1 = reinterpret_cast<T1 *>(inputs[0]->device_ptr());
    const auto *input2 = reinterpret_cast<T2 *>(inputs[1]->device_ptr());
    const auto *alpha = reinterpret_cast<S *>(inputs[2]->device_ptr());
    auto *output = reinterpret_cast<T *>(outputs[0]->device_ptr());
    if (output_size_ == 0) {
      MS_LOG(WARNING) << kernel_name_ << " output shape contain 0, output_shape: " << output_shape_;
      return true;
    }

    compute_func_(this, input1, input2, alpha, output);
    return true;
  }

 private:
  void InitBroadCast() {
    BroadcastIterator base_iter(input_shape1_, input_shape2_, output_shape_);
    base_iter.SetPos(0);
    input_index1_.clear();
    input_index2_.clear();
    input_index1_.resize(output_size_);
    input_index2_.resize(output_size_);
    for (size_t i = 0; i < output_size_; i++) {
      input_index1_[i] = base_iter.GetInputPosA();
      input_index2_[i] = base_iter.GetInputPosB();
      base_iter.GenNextPos();
    }
    is_init_broadcast_ = true;
  }
  void InitComputeFunc() {
    string dtype_desc;
    static std::unordered_map<std::string, TypeComputeFunc> arithmeticMathFuncMap;
    if constexpr (!((std::is_same_v<T, complex64>) || (std::is_same_v<T, complex128>))) {
      dtype_desc = "real data";
      arithmeticMathFuncMap = {
        {kAddExt, &ArithmeticExtCpuTypeFunc::AddExt},
        {kSubExt, &ArithmeticExtCpuTypeFunc::SubExt},
      };
    } else {
      dtype_desc = "complex data";
      arithmeticMathFuncMap = {{kAddExt, &ArithmeticExtCpuTypeFunc::AddExt},
                               {kSubExt, &ArithmeticExtCpuTypeFunc::SubExt}};
    }
    if (arithmeticMathFuncMap.find(kernel_name_) == arithmeticMathFuncMap.end()) {
      MS_LOG(EXCEPTION) << "For 'Arithmetic', it only supports operators in "
                        << Map2Str<std::unordered_map, TypeComputeFunc>(arithmeticMathFuncMap) << ", but got "
                        << kernel_name_ << " for " << dtype_desc << ".";
    }
    compute_func_ = arithmeticMathFuncMap.at(kernel_name_);
  }

  std::string kernel_name_;

  size_t output_size_{1};
  ArithmeticParameter op_para_{};

  ShapeVector input_shape1_;
  ShapeVector input_shape2_;
  ShapeVector input_shape3_;
  std::vector<size_t> input_index1_;
  std::vector<size_t> input_index2_;
  std::vector<size_t> input_index3_;
  std::vector<size_t> input_element_num1_;
  std::vector<size_t> input_element_num2_;
  std::vector<size_t> input_element_num3_;
  ShapeVector output_shape_;
  std::vector<size_t> output_element_num_;
  bool is_init_broadcast_{false};

  using TypeComputeFunc =
    std::function<void(ArithmeticExtCpuTypeFunc *, const T1 *in_x, const T2 *in_y, const S *alpha, T *out)>;
  TypeComputeFunc compute_func_{nullptr};
};

template <typename T, typename S, typename T1, typename T2>
void ArithmeticExtCpuTypeFunc<T, S, T1, T2>::AddExt(const T1 *input1, const T2 *input2, const S *alpha, T *out) {
  if constexpr (std::conjunction_v<std::is_same<T, float>, std::is_same<T1, float>, std::is_same<T2, float>>) {
    if (input_shape1_ == input_shape2_) {
      auto task = [input1, input2, alpha, out](size_t start, size_t end) {
        (void)ElementAddExt(input1 + start, input2 + start, static_cast<T>(*alpha), out + start, end - start);
      };
      ParallelLaunchAutoSearch(task, output_size_, this, &parallel_search_info_);
      return;
    }
    if (op_para_.in_elements_num0_ == 1 || op_para_.in_elements_num1_ == 1) {
      auto task = [this, input1, input2, alpha, out](size_t start, size_t end) {
        if (op_para_.in_elements_num0_ == 1) {
          (void)ElementOptAddExt(input1, input2 + start, static_cast<T>(*alpha), out + start, end - start, true);
        } else {
          (void)ElementOptAddExt(input1 + start, input2, static_cast<T>(*alpha), out + start, end - start, false);
        }
      };
      ParallelLaunchAutoSearch(task, output_size_, this, &parallel_search_info_);
      return;
    }
  }
  if (!is_init_broadcast_) {
    InitBroadCast();
  }
  auto task = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      const auto x = CastToOut<T>(input1[input_index1_[i]]);
      const auto y = CastToOut<T>(input2[input_index2_[i]]);
      const auto a = CastToOut<T>(*alpha);
      out[i] = static_cast<T>(x + y * a);
    }
  };
  ParallelLaunchAutoSearch(task, output_size_, this, &parallel_search_info_);
}

template <typename T, typename S, typename T1, typename T2>
void ArithmeticExtCpuTypeFunc<T, S, T1, T2>::SubExt(const T1 *input1, const T2 *input2, const S *alpha, T *out) {
  if constexpr (std::conjunction_v<std::is_same<T, float>, std::is_same<T1, float>, std::is_same<T2, float>>) {
    if (input_shape1_ == input_shape2_) {
      auto task = [input1, input2, alpha, out](size_t start, size_t end) {
        (void)ElementSubExt(input1 + start, input2 + start, static_cast<T>(*alpha), out + start, end - start);
      };
      ParallelLaunchAutoSearch(task, output_size_, this, &parallel_search_info_);
      return;
    }

    if (op_para_.in_elements_num0_ == 1 || op_para_.in_elements_num1_ == 1) {
      auto task = [this, input1, input2, alpha, out](size_t start, size_t end) {
        if (op_para_.in_elements_num0_ == 1) {
          (void)ElementOptSubExt(input1, input2 + start, static_cast<T>(*alpha), out + start, end - start, true);
        } else {
          (void)ElementOptSubExt(input1 + start, input2, static_cast<T>(*alpha), out + start, end - start, false);
        }
      };
      ParallelLaunchAutoSearch(task, output_size_, this, &parallel_search_info_);
      return;
    }
  }
  if (!is_init_broadcast_) {
    InitBroadCast();
  }
  auto task = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      const auto x = CastToOut<T>(input1[input_index1_[i]]);
      const auto y = CastToOut<T>(input2[input_index2_[i]]);
      const auto a = CastToOut<T>(*alpha);
      out[i] = static_cast<T>(x - y * a);
    }
  };
  ParallelLaunchAutoSearch(task, output_size_, this, &parallel_search_info_);
}

template <typename T, typename S>
std::shared_ptr<CpuKernelFunc> SpecializeArithFunc() {
  return std::make_shared<ArithmeticExtCpuTypeFunc<T, S>>();
}

// Template parameter order: input1_type, input2_type, alpha_type, out_type.
template <typename T1, typename T2, typename S, typename T>
std::shared_ptr<CpuKernelFunc> SpecializeArithFuncMix() {
  return std::make_shared<ArithmeticExtCpuTypeFunc<T, S, T1, T2>>();
}

using ArithmeticExtCpuFuncCreator = std::function<std::shared_ptr<CpuKernelFunc>()>;
#define ARITH_EXT_KERNEL_ATTR(in1_id, in2_id, alp_id, out_id, creator) \
  {KernelAttr().AddInputAttr(in1_id).AddInputAttr(in2_id).AddInputAttr(alp_id).AddOutputAttr(out_id), creator}

// Register symmetric mixed precision kernels: (a,b) and (b,a)
#define ARITH_EXT_MIX_SYM_RIGISTER(a_id, b_id, alp_id, out_id, out_cpp, a_cpp, b_cpp, alp_cpp)                 \
  ARITH_EXT_KERNEL_ATTR(a_id, b_id, alp_id, out_id, (SpecializeArithFuncMix<a_cpp, b_cpp, alp_cpp, out_cpp>)), \
    ARITH_EXT_KERNEL_ATTR(b_id, a_id, alp_id, out_id, (SpecializeArithFuncMix<b_cpp, a_cpp, alp_cpp, out_cpp>))

// MIX: mixed precision input1/input2, alpha is float32 + int64
#define ARITH_EXT_MIX_SYM_ALPHA_F32_I64(a_id, b_id, out_id, out_cpp, a_cpp, b_cpp)                  \
  ARITH_EXT_MIX_SYM_RIGISTER(a_id, b_id, kNumberTypeFloat32, out_id, out_cpp, a_cpp, b_cpp, float), \
    ARITH_EXT_MIX_SYM_RIGISTER(a_id, b_id, kNumberTypeInt64, out_id, out_cpp, a_cpp, b_cpp, int64_t)

// MIX: mixed precision input1/input2, alpha is int64 only (integral results)
#define ARITH_EXT_MIX_SYM_ALPHA_I64(a_id, b_id, out_id, out_cpp, a_cpp, b_cpp) \
  ARITH_EXT_MIX_SYM_RIGISTER(a_id, b_id, kNumberTypeInt64, out_id, out_cpp, a_cpp, b_cpp, int64_t)

// MIX (scalar-tensor keep): output keeps the (non-scalar) tensor dtype, alpha is int64 only.
// This is required to mint.add behavior when one operand is a 0-d Tensor (scalar tensor),
// where integral/integral combinations keep the tensor dtype rather than promoting to a wider dtype.
#define ARITH_EXT_MIX_SYM_KEEP_OUT_I64(out_id, oth_id, out_cpp, oth_cpp) \
  ARITH_EXT_MIX_SYM_RIGISTER(out_id, oth_id, kNumberTypeInt64, out_id, out_cpp, out_cpp, oth_cpp, int64_t)

// SAME: input1/input2/output are the same dtype, alpha is int64 only
#define ARITH_EXT_SAME_ALPHA_I64(out_id, out_cpp) \
  ARITH_EXT_KERNEL_ATTR(out_id, out_id, kNumberTypeInt64, out_id, (SpecializeArithFunc<out_cpp, int64_t>))

// SAME: input1/input2/output are the same dtype, alpha is float32 + int64
#define ARITH_EXT_SAME_ALPHA_F32_I64(out_id, out_cpp)                                                       \
  ARITH_EXT_KERNEL_ATTR(out_id, out_id, kNumberTypeFloat32, out_id, (SpecializeArithFunc<out_cpp, float>)), \
    ARITH_EXT_KERNEL_ATTR(out_id, out_id, kNumberTypeInt64, out_id, (SpecializeArithFunc<out_cpp, int64_t>))

// Boolean alpha is only supported for boolean results in torch.add.
#define ARITH_EXT_SAME_ALPHA_BOOL_I64(out_id, out_cpp)                                                  \
  ARITH_EXT_KERNEL_ATTR(out_id, out_id, kNumberTypeBool, out_id, (SpecializeArithFunc<out_cpp, bool>)), \
    ARITH_EXT_KERNEL_ATTR(out_id, out_id, kNumberTypeInt64, out_id, (SpecializeArithFunc<out_cpp, int64_t>))

static std::map<std::string, std::vector<std::pair<KernelAttr, ArithmeticExtCpuFuncCreator>>> kernel_attr_list = {
  {kAddExt,
   {ARITH_EXT_SAME_ALPHA_BOOL_I64(kNumberTypeBool, bool), ARITH_EXT_SAME_ALPHA_I64(kNumberTypeInt8, int8_t),
    ARITH_EXT_SAME_ALPHA_I64(kNumberTypeInt16, int16_t), ARITH_EXT_SAME_ALPHA_I64(kNumberTypeInt32, int32_t),
    ARITH_EXT_SAME_ALPHA_I64(kNumberTypeInt64, int64_t), ARITH_EXT_SAME_ALPHA_I64(kNumberTypeUInt8, uint8_t),
    ARITH_EXT_SAME_ALPHA_I64(kNumberTypeUInt16, uint16_t), ARITH_EXT_SAME_ALPHA_I64(kNumberTypeUInt32, uint32_t),
    ARITH_EXT_SAME_ALPHA_I64(kNumberTypeUInt64, uint64_t), ARITH_EXT_SAME_ALPHA_F32_I64(kNumberTypeFloat16, float16),
    ARITH_EXT_SAME_ALPHA_F32_I64(kNumberTypeFloat32, float), ARITH_EXT_SAME_ALPHA_F32_I64(kNumberTypeFloat64, double),
    ARITH_EXT_SAME_ALPHA_F32_I64(kNumberTypeBFloat16, bfloat16),
    ARITH_EXT_SAME_ALPHA_F32_I64(kNumberTypeComplex64, complex64),
    ARITH_EXT_SAME_ALPHA_F32_I64(kNumberTypeComplex128, complex128),

    // -------------------- MIX dtype --------------------
    // tensor + tensor promotion (mixed precision)
    // - bfloat16 as a hub dtype (promotes to float32/float64/complex accordingly)
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeBool, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    bool),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeComplex128, kNumberTypeComplex128, complex128,
                                    bfloat16, complex128),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeComplex64, kNumberTypeComplex64, complex64,
                                    bfloat16, complex64),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeFloat16, kNumberTypeFloat32, float, bfloat16,
                                    float16),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeFloat32, kNumberTypeFloat32, float, bfloat16,
                                    float),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeFloat64, kNumberTypeFloat64, double, bfloat16,
                                    double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeInt16, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    int16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeInt8, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeUInt16, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    uint16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeUInt32, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    uint32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeUInt64, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    uint64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeUInt8, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    uint8_t),

    // - bool mixing: only meaningful when promoted output is non-bool and alpha checks allow it
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBool, kNumberTypeComplex128, kNumberTypeComplex128, complex128, bool,
                                    complex128),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBool, kNumberTypeComplex64, kNumberTypeComplex64, complex64, bool,
                                    complex64),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBool, kNumberTypeFloat16, kNumberTypeFloat16, float16, bool, float16),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBool, kNumberTypeFloat32, kNumberTypeFloat32, float, bool, float),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBool, kNumberTypeFloat64, kNumberTypeFloat64, double, bool, double),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeBool, kNumberTypeInt16, kNumberTypeInt16, int16_t, bool, int16_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeBool, kNumberTypeInt32, kNumberTypeInt32, int32_t, bool, int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeBool, kNumberTypeInt64, kNumberTypeInt64, int64_t, bool, int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeBool, kNumberTypeInt8, kNumberTypeInt8, int8_t, bool, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeBool, kNumberTypeUInt8, kNumberTypeUInt8, uint8_t, bool, uint8_t),

    // - complex promotions: complex128 dominates; complex64 + float64 -> complex128
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeComplex64, kNumberTypeComplex128, complex128,
                                    complex128, complex64),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeFloat16, kNumberTypeComplex128, complex128,
                                    complex128, float16),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeFloat32, kNumberTypeComplex128, complex128,
                                    complex128, float),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeFloat64, kNumberTypeComplex128, complex128,
                                    complex128, double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeInt16, kNumberTypeComplex128, complex128,
                                    complex128, int16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeComplex128, complex128,
                                    complex128, int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeComplex128, complex128,
                                    complex128, int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeInt8, kNumberTypeComplex128, complex128,
                                    complex128, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex128, kNumberTypeUInt8, kNumberTypeComplex128, complex128,
                                    complex128, uint8_t),

    // - complex64 mixed with float/int/uint8
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeFloat16, kNumberTypeComplex64, complex64,
                                    complex64, float16),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeComplex64, complex64,
                                    complex64, float),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeComplex128, complex128,
                                    complex64, double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeInt16, kNumberTypeComplex64, complex64, complex64,
                                    int16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeComplex64, complex64, complex64,
                                    int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeComplex64, complex64, complex64,
                                    int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeInt8, kNumberTypeComplex64, complex64, complex64,
                                    int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeUInt8, kNumberTypeComplex64, complex64, complex64,
                                    uint8_t),

    // - float16 hub: float16 + float32/float64 promotes to float32/float64
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat32, float, float16, float),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeFloat64, kNumberTypeFloat64, double, float16,
                                    double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeInt16, kNumberTypeFloat16, float16, float16,
                                    int16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeFloat16, float16, float16,
                                    int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeFloat16, float16, float16,
                                    int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeInt8, kNumberTypeFloat16, float16, float16, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeUInt16, kNumberTypeFloat16, float16, float16,
                                    uint16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeUInt32, kNumberTypeFloat16, float16, float16,
                                    uint32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeUInt64, kNumberTypeFloat16, float16, float16,
                                    uint64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeUInt8, kNumberTypeFloat16, float16, float16,
                                    uint8_t),

    // - float32 hub: float32 + float64 promotes to float64; float32 + (int/uint) promotes to float32
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeFloat64, double, float, double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeInt16, kNumberTypeFloat32, float, float, int16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat32, float, float, int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeFloat32, float, float, int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeInt8, kNumberTypeFloat32, float, float, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeUInt16, kNumberTypeFloat32, float, float, uint16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeUInt32, kNumberTypeFloat32, float, float, uint32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeUInt64, kNumberTypeFloat32, float, float, uint64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeUInt8, kNumberTypeFloat32, float, float, uint8_t),

    // - float64 hub: float64 dominates over float16/float32/bfloat16 and over integral types
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeInt16, kNumberTypeFloat64, double, double, int16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeFloat64, double, double, int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeFloat64, double, double, int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeInt8, kNumberTypeFloat64, double, double, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeUInt16, kNumberTypeFloat64, double, double,
                                    uint16_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeUInt32, kNumberTypeFloat64, double, double,
                                    uint32_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeUInt64, kNumberTypeFloat64, double, double,
                                    uint64_t),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat64, kNumberTypeUInt8, kNumberTypeFloat64, double, double, uint8_t),

    // - integral-only promotions (alpha=int64 only): typical int/int and int/uint8 mixes
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt32, int32_t, int16_t, int32_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeInt64, int64_t, int16_t, int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt16, kNumberTypeInt8, kNumberTypeInt16, int16_t, int16_t, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt16, kNumberTypeUInt8, kNumberTypeInt16, int16_t, int16_t, uint8_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeInt64, int64_t, int32_t, int64_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt32, kNumberTypeInt8, kNumberTypeInt32, int32_t, int32_t, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt32, kNumberTypeUInt8, kNumberTypeInt32, int32_t, int32_t, uint8_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt64, kNumberTypeInt8, kNumberTypeInt64, int64_t, int64_t, int8_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt64, kNumberTypeUInt8, kNumberTypeInt64, int64_t, int64_t, uint8_t),
    ARITH_EXT_MIX_SYM_ALPHA_I64(kNumberTypeInt8, kNumberTypeUInt8, kNumberTypeInt16, int16_t, int8_t, uint8_t),

    // -------------------- Scalar tensor (0-d Tensor) --------------------
    // dtype behavior differs from tensor+tensor promotion in some cases.
    // These entries are intentionally grouped by the mismatch type to make auditing easier.

    // - Floating keep: keep the tensor dtype (matches torch scalar-tensor behavior)
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeFloat32, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    float),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeFloat64, kNumberTypeBFloat16, bfloat16, bfloat16,
                                    double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeBFloat16, kNumberTypeFloat16, float16, float16,
                                    bfloat16),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat16, float16, float16,
                                    float),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeFloat64, kNumberTypeFloat16, float16, float16,
                                    double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeFloat32, float, float, double),

    // - Complex keep: complex64 output even if tensor+tensor would promote to complex128 in some mixes
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeComplex64, complex64,
                                    complex64, double),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeComplex64, kNumberTypeComplex128, kNumberTypeComplex64, complex64,
                                    complex64, complex128),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeBFloat16, kNumberTypeComplex128, kNumberTypeComplex64, complex64,
                                    bfloat16, complex128),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat32, kNumberTypeComplex128, kNumberTypeComplex64, complex64, float,
                                    complex128),
    ARITH_EXT_MIX_SYM_ALPHA_F32_I64(kNumberTypeFloat16, kNumberTypeComplex128, kNumberTypeComplex64, complex64, float16,
                                    complex128),

    // - Integral keep: keep the tensor dtype (alpha=int64 only)
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt8, kNumberTypeUInt8, int8_t, uint8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt8, kNumberTypeInt16, int8_t, int16_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt8, kNumberTypeInt32, int8_t, int32_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt8, kNumberTypeInt64, int8_t, int64_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt16, kNumberTypeInt8, int16_t, int8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt16, kNumberTypeInt32, int16_t, int32_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt16, kNumberTypeInt64, int16_t, int64_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt16, kNumberTypeUInt8, int16_t, uint8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt32, kNumberTypeInt8, int32_t, int8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt32, kNumberTypeInt16, int32_t, int16_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt32, kNumberTypeInt64, int32_t, int64_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt32, kNumberTypeUInt8, int32_t, uint8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt64, kNumberTypeInt8, int64_t, int8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt64, kNumberTypeInt16, int64_t, int16_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt64, kNumberTypeInt32, int64_t, int32_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeInt64, kNumberTypeUInt8, int64_t, uint8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeUInt8, kNumberTypeInt8, uint8_t, int8_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeUInt8, kNumberTypeInt16, uint8_t, int16_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeUInt8, kNumberTypeInt32, uint8_t, int32_t),
    ARITH_EXT_MIX_SYM_KEEP_OUT_I64(kNumberTypeUInt8, kNumberTypeInt64, uint8_t, int64_t)}},
  {kSubExt,
   {{KernelAttr()
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt8),
     SpecializeArithFunc<int8_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt16),
     SpecializeArithFunc<int16_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt32),
     SpecializeArithFunc<int32_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32),
     SpecializeArithFunc<float, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt64),
     SpecializeArithFunc<int64_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat64),
     SpecializeArithFunc<double, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeUInt8),
     SpecializeArithFunc<uint8_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeUInt16),
     SpecializeArithFunc<uint16_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeUInt32),
     SpecializeArithFunc<uint32_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeUInt64),
     SpecializeArithFunc<uint64_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeBool)
       .AddInputAttr(kNumberTypeBool)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeBool),
     SpecializeArithFunc<bool, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat16),
     SpecializeArithFunc<float16, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeBFloat16)
       .AddInputAttr(kNumberTypeBFloat16)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeBFloat16),
     SpecializeArithFunc<bfloat16, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex64)
       .AddInputAttr(kNumberTypeComplex64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeComplex64),
     SpecializeArithFunc<complex64, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeComplex128),
     SpecializeArithFunc<complex128, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt8),
     SpecializeArithFunc<int8_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt16),
     SpecializeArithFunc<int16_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt32),
     SpecializeArithFunc<int32_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32),
     SpecializeArithFunc<float, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     SpecializeArithFunc<int64_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64),
     SpecializeArithFunc<double, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt8),
     SpecializeArithFunc<uint8_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt16),
     SpecializeArithFunc<uint16_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt32),
     SpecializeArithFunc<uint32_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt64),
     SpecializeArithFunc<uint64_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeBool)
       .AddInputAttr(kNumberTypeBool)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeBool),
     SpecializeArithFunc<bool, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16),
     SpecializeArithFunc<float16, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeBFloat16)
       .AddInputAttr(kNumberTypeBFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeBFloat16),
     SpecializeArithFunc<bfloat16, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex64)
       .AddInputAttr(kNumberTypeComplex64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex64),
     SpecializeArithFunc<complex64, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex128),
     SpecializeArithFunc<complex128, int64_t>}}}};
}  // namespace

bool ArithmeticExtCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  auto iter = kernel_attr_list.find(kernel_name_);
  if (iter == kernel_attr_list.end()) {
    MS_LOG(ERROR) << "For 'Arithmetic', the kernel name must be in "
                  << kernel::Map2Str<std::map, std::vector<std::pair<KernelAttr, ArithmeticExtCpuFuncCreator>>>(
                       kernel_attr_list)
                  << ", but got " << kernel_name_;
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For 'Arithmetic', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  func_obj_ = kernel_attr_list[kernel_name_][index].second();
  func_obj_->InitFunc(primitive_, inputs, outputs);
  return true;
}

int ArithmeticExtCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &outputs) {
  if (auto ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  return func_obj_->Resize(inputs, outputs);
}

std::vector<KernelAttr> ArithmeticExtCpuKernelMod::GetOpSupport() {
  auto iter = kernel_attr_list.find(kernel_type_);
  if (iter == kernel_attr_list.end()) {
    MS_LOG(EXCEPTION) << "Arithmetic cpu does not support " << kernel_type_;
  }

  std::vector<KernelAttr> support_list;
  (void)std::transform(iter->second.begin(), iter->second.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, ArithmeticExtCpuFuncCreator> &pair) { return pair.first; });

  return support_list;
}
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeCpuKernelMod, AddExt,
                                 []() { return std::make_shared<ArithmeticExtCpuKernelMod>(kAddExt); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeCpuKernelMod, SubExt,
                                 []() { return std::make_shared<ArithmeticExtCpuKernelMod>(kSubExt); });
}  // namespace arithmetic_ext_cpu
}  // namespace kernel
}  // namespace mindspore
