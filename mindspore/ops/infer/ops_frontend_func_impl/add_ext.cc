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
#include <map>
#include <type_traits>
#include <vector>
#include "ir/tensor_new.h"
#include "ir/scalar.h"
#include "infer/ops_func_impl/add_sub_ext.h"
#include "infer/ops_func_impl/add_sub_scalar.h"
#include "infer/ops_frontend_func_impl/add_ext_utils.h"
#include "ops/ops_frontend_func_impl.h"
#include "ops_utils/op_utils.h"
#include "utils/log_adapter.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
#include "utils/value_utils.h"

namespace mindspore {
namespace ops {
namespace add_ext_frontend {
inline bool IsStaticAndMatchedShape(const ShapeVector &x1_shape, const ShapeVector &x2_shape) {
  if (IsDynamic(x1_shape) || IsDynamic(x2_shape)) {
    return false;
  }
  return IsMactchedShapeInferValue(x1_shape, x2_shape);
}

inline TypeId InferPromoteTypeForAddExt(const std::string &op_name, TypeId input_type, TypeId other_type,
                                        TypeId alpha_type, bool input_is_scalar, bool other_is_scalar) {
  if (input_is_scalar && !other_is_scalar) {
    return AddSubScalarPromoteType(op_name, other_type, input_type, alpha_type);
  }
  if (!input_is_scalar && other_is_scalar) {
    return AddSubScalarPromoteType(op_name, input_type, other_type, alpha_type);
  }
  return AddSubExtPromoteType(op_name, input_type, other_type, alpha_type);
}

inline bool DispatchAlphaForAdd(TypeId promote_type, const void *x1_ptr, TypeId input_type, const void *x2_ptr,
                                TypeId other_type, bool input_is_scalar, bool other_is_scalar, TypeId alpha_type,
                                const ValuePtr &alpha_v, void *out_ptr, size_t data_size) {
  if (alpha_type == kNumberTypeBool) {
    const bool alpha = GetValue<bool>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, x1_ptr, input_type, x2_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  if (alpha_type == kNumberTypeInt64) {
    const int64_t alpha = GetValue<int64_t>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, x1_ptr, input_type, x2_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  if (alpha_type == kNumberTypeFloat32) {
    const float alpha = GetValue<float>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, x1_ptr, input_type, x2_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  if (alpha_type == kNumberTypeFloat64) {
    const double alpha = GetValue<double>(alpha_v);
    DispatchPromoteTypeByInputOtherAlpha(promote_type, x1_ptr, input_type, x2_ptr, other_type, input_is_scalar,
                                         other_is_scalar, &alpha, alpha_type, out_ptr, data_size);
    return true;
  }
  return false;
}
}  // namespace add_ext_frontend

class AddExtFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    // AddExt signature: (input, other, alpha)
    if (input_args.size() < kIndex3) {
      return nullptr;
    }

    auto x1 = input_args[kIndex0]->GetValue();
    auto x2 = input_args[kIndex1]->GetValue();
    auto alpha_v = input_args[kIndex2]->GetValue();
    if (x1 == nullptr || x2 == nullptr || alpha_v == nullptr || x1->isa<ValueAny>() || x2->isa<ValueAny>() ||
        alpha_v->isa<ValueAny>()) {
      return nullptr;
    }

    auto x1_tensor = x1->cast<tensor::TensorPtr>();
    auto x2_tensor = x2->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(x1_tensor);
    MS_EXCEPTION_IF_NULL(x2_tensor);

    // Only fold when input/other shapes match (consistent with Add frontend constant folding).
    auto x1_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
    auto x2_shape = input_args[kIndex1]->GetShape()->GetShapeVector();
    if (!add_ext_frontend::IsStaticAndMatchedShape(x1_shape, x2_shape)) {
      return nullptr;
    }

    const auto input_type = x1_tensor->data_type();
    const auto other_type = x2_tensor->data_type();
    const auto alpha_type = input_args[kIndex2]->GetType()->type_id();

    const bool is_input_scalar = x1_shape.empty();
    const bool is_other_scalar = x2_shape.empty();
    const auto promote_type = add_ext_frontend::InferPromoteTypeForAddExt(primitive->name(), input_type, other_type,
                                                                          alpha_type, is_input_scalar, is_other_scalar);
    if (promote_type == kTypeUnknown) {
      return nullptr;
    }

    auto out_shape = (x1_shape.size() != 0) ? x1_shape : x2_shape;
    auto result_tensor = tensor::from_spec(promote_type, out_shape, device::DeviceType::kCPU);
    MS_EXCEPTION_IF_NULL(result_tensor);
    auto data_size = result_tensor->DataSize();

    auto x1_tensor_cpu = x1_tensor->cpu();
    auto x2_tensor_cpu = x2_tensor->cpu();

    if (!add_ext_frontend::DispatchAlphaForAdd(promote_type, x1_tensor_cpu->data_c(), input_type,
                                               x2_tensor_cpu->data_c(), other_type, is_input_scalar, is_other_scalar,
                                               alpha_type, alpha_v, result_tensor->data_c(), data_size)) {
      MS_LOG(DEBUG) << "For '" << primitive->name() << "', alpha type is not supported for InferValue, but got "
                    << TypeIdToString(alpha_type) << ".";
      return nullptr;
    }
    return result_tensor;
  }
};

REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("AddExt", AddExtFrontendFuncImpl);
}  // namespace ops
}  // namespace mindspore
