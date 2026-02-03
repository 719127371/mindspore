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

#include "kernel/gpu/cuda/math/binary_ext_ops_gpu_kernel.h"
#include <memory>
#include "primitive/math_ops.h"
#include "primitive/comparison_ops.h"
#include "kernel/gpu/cuda/math/broadcast_public.h"

namespace mindspore {
namespace kernel {
bool BroadcastExtOptGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto iter = kBroadcastOpMap.find(kernel_name_);
  if (iter != kBroadcastOpMap.end()) {
    op_type_ = iter->second;
  } else {
    MS_LOG(ERROR) << "For BroadcastExtOptGpuKernelMod, it does not support this op: " << kernel_name_;
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = supported_type_map_.find(kernel_name_)->second[index].second;
  return true;
}

int BroadcastExtOptGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  if (int ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto in0_shape = inputs[kIndex0]->GetShapeVector();
  auto in1_shape = inputs[kIndex1]->GetShapeVector();
  auto out_shape = outputs[kIndex0]->GetShapeVector();
  if (in0_shape.size() == 0) {
    in0_shape.emplace_back(1);
  }
  if (in1_shape.size() == 0) {
    in1_shape.emplace_back(1);
  }
  if (out_shape.size() == 0) {
    out_shape.emplace_back(1);
  }
  is_null_input_ = CHECK_SHAPE_NULL(in0_shape, kernel_name_, "input_0") ||
                   CHECK_SHAPE_NULL(in1_shape, kernel_name_, "input_1") ||
                   CHECK_SHAPE_NULL(out_shape, kernel_name_, "output_0");
  if (is_null_input_) {
    return KRET_OK;
  }
  SimplifyBinaryBroadcastShape(in0_shape, in1_shape, out_shape, &simplified_in0_shape_, &simplified_in1_shape_,
                               &simplified_out_shape_);
  auto input0_num = SizeOf(simplified_in0_shape_);
  auto input1_num = SizeOf(simplified_in1_shape_);
  if (input0_num > 1 && input1_num > 1 && IsBinaryBroadcast(simplified_in0_shape_, simplified_in1_shape_)) {
    is_broadcast_ = true;
  } else {
    is_broadcast_ = false;
  }
  return KRET_OK;
}

template <BinaryOpType op, typename In0_t, typename In1_t, typename In2_t, typename Out_t>
bool BroadcastExtOptGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                               const std::vector<KernelTensor *> &outputs) {
  auto lhs = GetDeviceAddress<In0_t>(inputs, kIndex0);
  auto rhs = GetDeviceAddress<In1_t>(inputs, kIndex1);
  auto alpha = GetDeviceAddress<In2_t>(inputs, kIndex2);
  auto out = GetDeviceAddress<Out_t>(outputs, kIndex0);
  auto status = BinaryExtOpWithBroadcastCudaFunc<op, In0_t, In1_t, In2_t, Out_t>(
    is_broadcast_, simplified_in0_shape_, simplified_in1_shape_, simplified_out_shape_, lhs, rhs, alpha, out,
    device_id_, cuda_stream_);
  CHECK_CUDA_STATUS(status, kernel_name_);
  return true;
}

std::vector<KernelAttr> BroadcastExtOptGpuKernelMod::GetOpSupport() {
  auto iter = supported_type_map_.find(kernel_name_);
  std::vector<KernelAttr> support_list;
  if (iter != supported_type_map_.end()) {
    (void)std::transform(
      iter->second.begin(), iter->second.end(), std::back_inserter(support_list),
      [](const std::pair<KernelAttr, BroadcastExtOptGpuKernelMod::BroadCastFunc> &item) { return item.first; });
  }
  return support_list;
}
#define MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, NUM_TYPE, TYPE, ALPHA_TYPE, ALPHA_NUM_TYPE)                      \
  {KernelAttr().AddInputAttr(NUM_TYPE).AddInputAttr(NUM_TYPE).AddInputAttr(ALPHA_NUM_TYPE).AddOutputAttr(NUM_TYPE), \
   &BroadcastExtOptGpuKernelMod::LaunchKernel<OP_TYPE, TYPE, TYPE, ALPHA_TYPE, TYPE>}

#define MS_REG_BROADCAST_OP_MIX_TYPE_EXT(OP_TYPE, IN0_NUM, IN1_NUM, OUT_NUM, IN0_T, IN1_T, OUT_T, ALPHA_T, ALPHA_NUM) \
  {KernelAttr().AddInputAttr(IN0_NUM).AddInputAttr(IN1_NUM).AddInputAttr(ALPHA_NUM).AddOutputAttr(OUT_NUM),           \
   &BroadcastExtOptGpuKernelMod::LaunchKernel<OP_TYPE, IN0_T, IN1_T, ALPHA_T, OUT_T>}

#define MS_REG_BROADCAST_OP_MIX_SYM_TYPE_EXT(OP_TYPE, A_NUM, B_NUM, OUT_NUM, A_T, B_T, OUT_T, ALPHA_T, ALPHA_NUM) \
  MS_REG_BROADCAST_OP_MIX_TYPE_EXT(OP_TYPE, A_NUM, B_NUM, OUT_NUM, A_T, B_T, OUT_T, ALPHA_T, ALPHA_NUM),          \
    MS_REG_BROADCAST_OP_MIX_TYPE_EXT(OP_TYPE, B_NUM, A_NUM, OUT_NUM, B_T, A_T, OUT_T, ALPHA_T, ALPHA_NUM)

#define MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, A_NUM, B_NUM, OUT_NUM, A_T, B_T, OUT_T)                  \
  MS_REG_BROADCAST_OP_MIX_SYM_TYPE_EXT(OP_TYPE, A_NUM, B_NUM, OUT_NUM, A_T, B_T, OUT_T, float, kNumberTypeFloat32), \
    MS_REG_BROADCAST_OP_MIX_SYM_TYPE_EXT(OP_TYPE, A_NUM, B_NUM, OUT_NUM, A_T, B_T, OUT_T, int64_t, kNumberTypeInt64)

#define MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, A_NUM, B_NUM, OUT_NUM, A_T, B_T, OUT_T) \
  MS_REG_BROADCAST_OP_MIX_SYM_TYPE_EXT(OP_TYPE, A_NUM, B_NUM, OUT_NUM, A_T, B_T, OUT_T, int64_t, kNumberTypeInt64)

// MIX dtype registrations (tensor + tensor promotion), aligned with CPU AddExt, excluding bfloat16.
#define MS_REG_BROADCAST_OP_EXT_MIX_TYPE(OP_TYPE)                                                                      \
  /* float promotions */                                                                                               \
  MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat32, half, \
                                            float, float),                                                             \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeFloat64, kNumberTypeFloat64,     \
                                              half, double, double),                                                   \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeFloat64,     \
                                              float, double, double),                                                  \
                                                                                                                       \
    /* float + int/uint */                                                                                             \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeInt8, kNumberTypeFloat16, half,  \
                                              int8_t, half),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeUInt8, kNumberTypeFloat16, half, \
                                              uint8_t, half),                                                          \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeUInt16, kNumberTypeFloat16,      \
                                              half, uint16_t, half),                                                   \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeUInt32, kNumberTypeFloat16,      \
                                              half, uint32_t, half),                                                   \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeUInt64, kNumberTypeFloat16,      \
                                              half, uint64_t, half),                                                   \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeInt16, kNumberTypeFloat16, half, \
                                              int16_t, half),                                                          \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeFloat16, half, \
                                              int32_t, half),                                                          \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeFloat16, half, \
                                              int64_t, half),                                                          \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeInt8, kNumberTypeFloat32, float, \
                                              int8_t, float),                                                          \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeUInt8, kNumberTypeFloat32,       \
                                              float, uint8_t, float),                                                  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeUInt16, kNumberTypeFloat32,      \
                                              float, uint16_t, float),                                                 \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeUInt32, kNumberTypeFloat32,      \
                                              float, uint32_t, float),                                                 \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeUInt64, kNumberTypeFloat32,      \
                                              float, uint64_t, float),                                                 \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeInt16, kNumberTypeFloat32,       \
                                              float, int16_t, float),                                                  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat32,       \
                                              float, int32_t, float),                                                  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeFloat32,       \
                                              float, int64_t, float),                                                  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeInt8, kNumberTypeFloat64,        \
                                              double, int8_t, double),                                                 \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeUInt8, kNumberTypeFloat64,       \
                                              double, uint8_t, double),                                                \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeUInt16, kNumberTypeFloat64,      \
                                              double, uint16_t, double),                                               \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeUInt32, kNumberTypeFloat64,      \
                                              double, uint32_t, double),                                               \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeUInt64, kNumberTypeFloat64,      \
                                              double, uint64_t, double),                                               \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeInt16, kNumberTypeFloat64,       \
                                              double, int16_t, double),                                                \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeFloat64,       \
                                              double, int32_t, double),                                                \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeFloat64,       \
                                              double, int64_t, double),                                                \
                                                                                                                       \
    /* bool mixing */                                                                                                  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeBool, kNumberTypeFloat16, kNumberTypeFloat16, bool,  \
                                              half, half),                                                             \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeBool, kNumberTypeFloat32, kNumberTypeFloat32, bool,  \
                                              float, float),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeBool, kNumberTypeFloat64, kNumberTypeFloat64, bool,  \
                                              double, double),                                                         \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeBool, kNumberTypeComplex64, kNumberTypeComplex64,    \
                                              bool, Complex<float>, Complex<float>),                                   \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeBool, kNumberTypeComplex128, kNumberTypeComplex128,  \
                                              bool, Complex<double>, Complex<double>),                                 \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeBool, kNumberTypeInt8, kNumberTypeInt8, bool, int8_t,    \
                                          int8_t),                                                                     \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeBool, kNumberTypeUInt8, kNumberTypeUInt8, bool, uint8_t, \
                                          uint8_t),                                                                    \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeBool, kNumberTypeInt16, kNumberTypeInt16, bool, int16_t, \
                                          int16_t),                                                                    \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeBool, kNumberTypeInt32, kNumberTypeInt32, bool, int32_t, \
                                          int32_t),                                                                    \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeBool, kNumberTypeInt64, kNumberTypeInt64, bool, int64_t, \
                                          int64_t),                                                                    \
                                                                                                                       \
    /* integral-only promotions (alpha=int64 only) */                                                                  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt32, int16_t,      \
                                          int32_t, int32_t),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeInt64, kNumberTypeInt64, int16_t,      \
                                          int64_t, int64_t),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeInt8, kNumberTypeInt16, int16_t,       \
                                          int8_t, int16_t),                                                            \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeUInt8, kNumberTypeInt16, int16_t,      \
                                          uint8_t, int16_t),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt32, kNumberTypeInt64, kNumberTypeInt64, int32_t,      \
                                          int64_t, int64_t),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt32, kNumberTypeInt8, kNumberTypeInt32, int32_t,       \
                                          int8_t, int32_t),                                                            \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt32, kNumberTypeUInt8, kNumberTypeInt32, int32_t,      \
                                          uint8_t, int32_t),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt64, kNumberTypeInt8, kNumberTypeInt64, int64_t,       \
                                          int8_t, int64_t),                                                            \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt64, kNumberTypeUInt8, kNumberTypeInt64, int64_t,      \
                                          uint8_t, int64_t),                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_I64(OP_TYPE, kNumberTypeInt8, kNumberTypeUInt8, kNumberTypeInt16, int8_t,        \
                                          uint8_t, int16_t),                                                           \
                                                                                                                       \
    /* complex promotions */                                                                                           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeFloat64,                      \
                                              kNumberTypeComplex128, Complex<double>, double, Complex<double>),        \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeComplex64,                    \
                                              kNumberTypeComplex128, Complex<double>, Complex<float>,                  \
                                              Complex<double>),                                                        \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeFloat64,                       \
                                              kNumberTypeComplex128, Complex<float>, double, Complex<double>),         \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeFloat32,                      \
                                              kNumberTypeComplex128, Complex<double>, float, Complex<double>),         \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeFloat16,                      \
                                              kNumberTypeComplex128, Complex<double>, half, Complex<double>),          \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeComplex64, \
                                              Complex<float>, float, Complex<float>),                                  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeFloat16, kNumberTypeComplex64, \
                                              Complex<float>, half, Complex<float>),                                   \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeInt8, kNumberTypeComplex64,    \
                                              Complex<float>, int8_t, Complex<float>),                                 \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeUInt8, kNumberTypeComplex64,   \
                                              Complex<float>, uint8_t, Complex<float>),                                \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeInt16, kNumberTypeComplex64,   \
                                              Complex<float>, int16_t, Complex<float>),                                \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeComplex64,   \
                                              Complex<float>, int32_t, Complex<float>),                                \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeComplex64,   \
                                              Complex<float>, int64_t, Complex<float>),                                \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeInt8, kNumberTypeComplex128,  \
                                              Complex<double>, int8_t, Complex<double>),                               \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeUInt8, kNumberTypeComplex128, \
                                              Complex<double>, uint8_t, Complex<double>),                              \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeInt16, kNumberTypeComplex128, \
                                              Complex<double>, int16_t, Complex<double>),                              \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeComplex128, \
                                              Complex<double>, int32_t, Complex<double>),                              \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeComplex128, \
                                              Complex<double>, int64_t, Complex<double>)

// Scalar-tensor(0-d Tensor) keep-out registrations, aligned with CPU AddExt, excluding bfloat16.
#define MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, OUT_NUM, OTH_NUM, OUT_T, OTH_T)                \
  MS_REG_BROADCAST_OP_MIX_SYM_TYPE_EXT(OP_TYPE, OUT_NUM, OTH_NUM, OUT_NUM, OUT_T, OTH_T, OUT_T, int64_t, \
                                       kNumberTypeInt64)

#define MS_REG_BROADCAST_OP_EXT_SCALAR_TENSOR_KEEP_TYPE(OP_TYPE)                                                       \
  MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat16, half, \
                                            float, half),                                                              \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeFloat64, kNumberTypeFloat16,     \
                                              half, double, half),                                                     \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeFloat32,     \
                                              float, double, float),                                                   \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeComplex64, \
                                              Complex<float>, double, Complex<float>),                                 \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeComplex64, kNumberTypeComplex128,                    \
                                              kNumberTypeComplex64, Complex<float>, Complex<double>, Complex<float>),  \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat32, kNumberTypeComplex128,                      \
                                              kNumberTypeComplex64, float, Complex<double>, Complex<float>),           \
    MS_REG_BROADCAST_OP_MIX_SYM_ALPHA_F32_I64(OP_TYPE, kNumberTypeFloat16, kNumberTypeComplex128,                      \
                                              kNumberTypeComplex64, half, Complex<double>, Complex<float>),            \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt8, kNumberTypeUInt8, int8_t, uint8_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt8, kNumberTypeInt16, int8_t, int16_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt8, kNumberTypeInt32, int8_t, int32_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt8, kNumberTypeInt64, int8_t, int64_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeInt8, int16_t, int8_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeInt32, int16_t, int32_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeInt64, int16_t, int64_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt16, kNumberTypeUInt8, int16_t, uint8_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt32, kNumberTypeInt8, int32_t, int8_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt32, kNumberTypeInt16, int32_t, int16_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt32, kNumberTypeInt64, int32_t, int64_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt32, kNumberTypeUInt8, int32_t, uint8_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt64, kNumberTypeInt8, int64_t, int8_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt64, kNumberTypeInt16, int64_t, int16_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt64, kNumberTypeInt32, int64_t, int32_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeInt64, kNumberTypeUInt8, int64_t, uint8_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeUInt8, kNumberTypeInt8, uint8_t, int8_t),             \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeUInt8, kNumberTypeInt16, uint8_t, int16_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeUInt8, kNumberTypeInt32, uint8_t, int32_t),           \
    MS_REG_BROADCAST_OP_MIX_SYM_KEEP_OUT_I64(OP_TYPE, kNumberTypeUInt8, kNumberTypeInt64, uint8_t, int64_t)

#define MS_REG_BROADCAST_OP_ALL_TYPE_EXT(OP_TYPE)                                                                  \
  MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeBool, bool, int64_t, kNumberTypeInt64),                    \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeUInt8, uint8_t, int64_t, kNumberTypeInt64),              \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeUInt16, uint16_t, int64_t, kNumberTypeInt64),            \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeUInt32, uint32_t, int64_t, kNumberTypeInt64),            \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeUInt64, uint64_t, int64_t, kNumberTypeInt64),            \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeInt8, int8_t, int64_t, kNumberTypeInt64),                \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeInt16, int16_t, int64_t, kNumberTypeInt64),              \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeInt32, int32_t, int64_t, kNumberTypeInt64),              \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeInt64, int64_t, int64_t, kNumberTypeInt64),              \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeFloat16, half, float, kNumberTypeFloat32),               \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeFloat32, float, float, kNumberTypeFloat32),              \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeFloat64, double, float, kNumberTypeFloat32),             \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeFloat16, half, int64_t, kNumberTypeInt64),               \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeFloat32, float, int64_t, kNumberTypeInt64),              \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeFloat64, double, int64_t, kNumberTypeInt64),             \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeComplex64, Complex<float>, int64_t, kNumberTypeInt64),   \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeComplex128, Complex<double>, int64_t, kNumberTypeInt64), \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeComplex64, Complex<float>, float, kNumberTypeFloat32),   \
    MS_REG_BROADCAST_OP_SAME_TYPE_EXT(OP_TYPE, kNumberTypeComplex128, Complex<double>, float, kNumberTypeFloat32)

std::map<std::string, std::vector<std::pair<KernelAttr, BroadcastExtOptGpuKernelMod::BroadCastFunc>>>
  BroadcastExtOptGpuKernelMod::supported_type_map_ = {
    {"AddExt",
     {MS_REG_BROADCAST_OP_ALL_TYPE_EXT(BinaryOpType::kAddExt),
      // For bool output, torch.add supports boolean alpha in addition to int64 alpha.
      MS_REG_BROADCAST_OP_SAME_TYPE_EXT(BinaryOpType::kAddExt, kNumberTypeBool, bool, bool, kNumberTypeBool),
      MS_REG_BROADCAST_OP_EXT_MIX_TYPE(BinaryOpType::kAddExt),
      MS_REG_BROADCAST_OP_EXT_SCALAR_TENSOR_KEEP_TYPE(BinaryOpType::kAddExt)}},
    {"SubExt", {MS_REG_BROADCAST_OP_ALL_TYPE_EXT(BinaryOpType::kSubExt)}},
};

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, AddExt,
                                 []() { return std::make_shared<BroadcastExtOptGpuKernelMod>("AddExt"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, SubExt,
                                 []() { return std::make_shared<BroadcastExtOptGpuKernelMod>("SubExt"); });
}  // namespace kernel
}  // namespace mindspore
