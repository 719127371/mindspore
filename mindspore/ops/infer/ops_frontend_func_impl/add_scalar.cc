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

namespace mindspore {
namespace ops {
namespace add_scalar_frontend {
struct AddScalarOtherStorage {
  TypeId type{kTypeUnknown};
  // cppcheck-suppress unreadVariable
  union {
    bool b1;
    int64_t i64;
    float f32;
    double f64;
  } value{};
};

inline bool ParseOtherScalar(const ValuePtr &other_v, TypeId other_type, AddScalarOtherStorage *storage,
                             const void **other_ptr) {
  MS_EXCEPTION_IF_NULL(storage);
  MS_EXCEPTION_IF_NULL(other_ptr);
  *other_ptr = nullptr;
  if (other_type == kNumberTypeBool && other_v->isa<BoolImm>()) {
    storage->type = kNumberTypeBool;
    storage->value.b1 = GetValue<bool>(other_v);
    *other_ptr = &(storage->value.b1);
    return true;
  }
  if (other_type == kNumberTypeInt64 && other_v->isa<Int64Imm>()) {
    storage->type = kNumberTypeInt64;
    storage->value.i64 = GetValue<int64_t>(other_v);
    *other_ptr = &(storage->value.i64);
    return true;
  }
  if (other_type == kNumberTypeFloat32 && other_v->isa<FP32Imm>()) {
    storage->type = kNumberTypeFloat32;
    storage->value.f32 = GetValue<float>(other_v);
    *other_ptr = &(storage->value.f32);
    return true;
  }
  if (other_type == kNumberTypeFloat64 && other_v->isa<FP64Imm>()) {
    storage->type = kNumberTypeFloat64;
    storage->value.f64 = GetValue<double>(other_v);
    *other_ptr = &(storage->value.f64);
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
}  // namespace add_scalar_frontend

class AddScalarFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    // AddScalar signature: (input, other, alpha)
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

    auto input_tensor = input_v->cast<tensor::TensorPtr>();
    if (input_tensor == nullptr) {
      return nullptr;
    }

    auto input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
    if (IsDynamic(input_shape)) {
      return nullptr;
    }

    const auto input_type = input_tensor->data_type();
    const auto other_type = input_args[kIndex1]->GetType()->type_id();
    const auto alpha_type = input_args[kIndex2]->GetType()->type_id();

    // Infer promote_type (align with AddSubScalarFuncImpl::InferType).
    const auto promote_type = AddSubScalarPromoteType(primitive->name(), input_type, other_type, alpha_type);
    if (promote_type == kTypeUnknown) {
      return nullptr;
    }

    auto result_tensor = tensor::from_spec(promote_type, input_shape, device::DeviceType::kCPU);
    MS_EXCEPTION_IF_NULL(result_tensor);
    auto data_size = result_tensor->DataSize();

    auto input_tensor_cpu = input_tensor->cpu();
    auto input_ptr = input_tensor_cpu->data_c();
    auto out_ptr = result_tensor->data_c();

    const void *other_ptr = nullptr;
    add_scalar_frontend::AddScalarOtherStorage other_storage;
    if (!add_scalar_frontend::ParseOtherScalar(other_v, other_type, &other_storage, &other_ptr)) {
      return nullptr;
    }

    if (!add_scalar_frontend::DispatchAlphaForAdd(promote_type, input_ptr, input_type, other_ptr, other_type, false,
                                                  true, alpha_type, alpha_v, out_ptr, data_size)) {
      return nullptr;
    }

    return result_tensor;
  }
};

REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("AddScalar", AddScalarFrontendFuncImpl);
}  // namespace ops
}  // namespace mindspore
