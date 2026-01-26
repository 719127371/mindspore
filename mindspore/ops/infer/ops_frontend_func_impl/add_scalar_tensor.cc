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

#include <complex>
#include <vector>
#include "abstract/abstract_value.h"
#include "infer/ops_frontend_func_impl/add_ext_utils.h"
#include "infer/ops_func_impl/add_sub_scalar.h"
#include "ir/scalar.h"
#include "ir/tensor_new.h"
#include "ops/ops_frontend_func_impl.h"
#include "ops_utils/op_utils.h"
#include "utils/log_adapter.h"
#include "utils/value_utils.h"

namespace mindspore {
namespace ops {
namespace add_scalar_tensor_frontend {
struct AddScalarTensorInputStorage {
  TypeId type{kTypeUnknown};
  // cppcheck-suppress unreadVariable
  union {
    bool b1;
    int64_t i64;
    float f32;
    double f64;
  } value{};
};

inline bool ParseInputScalar(const ValuePtr &input_v, TypeId input_type, AddScalarTensorInputStorage *storage,
                             const void **input_ptr) {
  MS_EXCEPTION_IF_NULL(storage);
  MS_EXCEPTION_IF_NULL(input_ptr);
  *input_ptr = nullptr;
  if (input_type == kNumberTypeBool && input_v->isa<BoolImm>()) {
    storage->type = kNumberTypeBool;
    storage->value.b1 = GetValue<bool>(input_v);
    *input_ptr = &(storage->value.b1);
    return true;
  }
  if (input_type == kNumberTypeInt64 && input_v->isa<Int64Imm>()) {
    storage->type = kNumberTypeInt64;
    storage->value.i64 = GetValue<int64_t>(input_v);
    *input_ptr = &(storage->value.i64);
    return true;
  }
  if (input_type == kNumberTypeFloat32 && input_v->isa<FP32Imm>()) {
    storage->type = kNumberTypeFloat32;
    storage->value.f32 = GetValue<float>(input_v);
    *input_ptr = &(storage->value.f32);
    return true;
  }
  if (input_type == kNumberTypeFloat64 && input_v->isa<FP64Imm>()) {
    storage->type = kNumberTypeFloat64;
    storage->value.f64 = GetValue<double>(input_v);
    *input_ptr = &(storage->value.f64);
    return true;
  }
  return false;
}

inline bool DispatchAlphaForAdd(TypeId promote_type, const void *input_ptr, TypeId input_type, const void *other_ptr,
                                TypeId other_type, bool input_is_scalar, bool other_is_scalar, TypeId alpha_type,
                                const ValuePtr &alpha_v, void *out_ptr, size_t data_size) {
  if (alpha_type == kNumberTypeBool) {
    const bool alpha = GetValue<bool>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, input_ptr, input_type, other_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  if (alpha_type == kNumberTypeInt64) {
    const int64_t alpha = GetValue<int64_t>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, input_ptr, input_type, other_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  if (alpha_type == kNumberTypeFloat32) {
    const float alpha = GetValue<float>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, input_ptr, input_type, other_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  if (alpha_type == kNumberTypeFloat64) {
    const double alpha = GetValue<double>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, input_ptr, input_type, other_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  return false;
}
}  // namespace add_scalar_tensor_frontend

class AddScalarTensorFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    // AddScalarTensor signature: (input(scalar), other(tensor), alpha)
    if (input_args.size() < kIndex3) {
      return nullptr;
    }

    auto input_v = input_args[kIndex0]->GetValue();
    auto other_v = input_args[kIndex1]->GetValue();
    auto alpha_v = input_args[kIndex2]->GetValue();
    if (input_v == nullptr || other_v == nullptr || alpha_v == nullptr || input_v->isa<ValueAny>() ||
        other_v->isa<ValueAny>() || alpha_v->isa<ValueAny>()) {
      return nullptr;
    }

    auto other_tensor = other_v->cast<tensor::TensorPtr>();
    if (other_tensor == nullptr) {
      return nullptr;
    }

    // Only fold when shapes are static. (Other is the output shape for AddScalarTensor.)
    auto other_shape = input_args[kIndex1]->GetShape()->GetShapeVector();
    if (IsDynamic(other_shape)) {
      return nullptr;
    }

    // Resolve input scalar (must be a scalar value).
    const auto input_type = input_args[kIndex0]->GetType()->type_id();
    const auto other_type = other_tensor->data_type();
    const auto alpha_type = input_args[kIndex2]->GetType()->type_id();

    // Infer promote_type (align with AddScalarTensorFuncImpl::InferType).
    const auto promote_type = AddSubScalarPromoteType(primitive->name(), other_type, input_type, alpha_type);
    if (promote_type == kTypeUnknown) {
      return nullptr;
    }

    auto result_tensor = tensor::from_spec(promote_type, other_shape, device::DeviceType::kCPU);
    MS_EXCEPTION_IF_NULL(result_tensor);
    auto data_size = result_tensor->DataSize();

    auto other_tensor_cpu = other_tensor->cpu();
    auto other_ptr = other_tensor_cpu->data_c();

    const void *input_ptr = nullptr;
    add_scalar_tensor_frontend::AddScalarTensorInputStorage input_storage;
    if (!add_scalar_tensor_frontend::ParseInputScalar(input_v, input_type, &input_storage, &input_ptr)) {
      return nullptr;
    }

    if (!add_scalar_tensor_frontend::DispatchAlphaForAdd(promote_type, input_ptr, input_type, other_ptr, other_type,
                                                         true, false, alpha_type, alpha_v, result_tensor->data_c(),
                                                         data_size)) {
      return nullptr;
    }

    return result_tensor;
  }
};

REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("AddScalarTensor", AddScalarTensorFrontendFuncImpl);
}  // namespace ops
}  // namespace mindspore
