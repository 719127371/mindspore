/**
 * Copyright 2024-2026 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/add_sub_ext.h"
#include <string>
#include "include/op_enum.h"
#include "ops_utils/op_utils.h"
#include "infer/ops_func_impl/add_sub_scalar.h"

namespace mindspore {
namespace ops {
namespace add_sub_ext_internal {
static inline void CheckAlphaTypeWithPromoteType(const std::string &op_name, TypeId promote_type, TypeId alpha_type,
                                                 TypeId input_type, TypeId other_type) {
  // Floating alpha cannot lead to an integral/bool promoted output; otherwise we would lose the fractional part.
  if (IsFloatingType(alpha_type) && (IsIntegralType(promote_type) || IsBoolType(promote_type))) {
    MS_EXCEPTION(TypeError) << "For '" << op_name
                            << "', floating alpha need floating/complex promote_type, but got input="
                            << TypeIdToString(input_type) << ", other=" << TypeIdToString(other_type)
                            << ", promote_type=" << TypeIdToString(promote_type);
  }
  // Complex alpha cannot lead to an integral/bool promoted output.
  if (IsComplexType(alpha_type) && (IsIntegralType(promote_type) || IsBoolType(promote_type))) {
    MS_EXCEPTION(TypeError) << "For '" << op_name
                            << "', complex alpha need floating/complex promote_type, but got input="
                            << TypeIdToString(input_type) << ", other=" << TypeIdToString(other_type)
                            << ", promote_type=" << TypeIdToString(promote_type);
  }
  // Bool alpha is only meaningful for bool computation (e.g., boolean add/sub variants).
  if (IsBoolType(alpha_type) && !IsBoolType(promote_type)) {
    MS_EXCEPTION(TypeError) << "For '" << op_name
                            << "', boolean alpha only supported for boolean promote_type, but got input="
                            << TypeIdToString(input_type) << ", other=" << TypeIdToString(other_type)
                            << ", promote_type=" << TypeIdToString(promote_type);
  }
  // If alpha is complex, output must be complex as well (no implicit dropping of imaginary part).
  if (IsComplexType(alpha_type) && !IsComplexType(promote_type)) {
    MS_EXCEPTION(TypeError) << "For '" << op_name << "', complex alpha need complex promote_type, but got input="
                            << TypeIdToString(input_type) << ", other=" << TypeIdToString(other_type)
                            << ", promote_type=" << TypeIdToString(promote_type);
  }
}
}  // namespace add_sub_ext_internal

TypeId AddSubExtPromoteType(const std::string &op_name, TypeId input_type, TypeId other_type, TypeId alpha_type) {
  auto promote_type = PromoteType(input_type, other_type, op_name);
  add_sub_ext_internal::CheckAlphaTypeWithPromoteType(op_name, promote_type, alpha_type, input_type, other_type);
  return promote_type;
}

ShapeArray AddSubExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto input_shape = input_infos[kIndex0]->GetShape();
  auto other_shape = input_infos[kIndex1]->GetShape();
  auto output_shape = CalBroadCastShape(input_shape, other_shape, primitive->name(), "input", "other");
  return {std::move(output_shape)};
}

std::vector<TypeId> AddSubExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const InferInfoPtrList &input_infos) const {
  auto input_type = input_infos[kIndex0]->GetType();
  auto other_type = input_infos[kIndex1]->GetType();
  auto alpha_type = input_infos[kIndex2]->GetType();

  CheckType(common_valid_type_ids_with_complex_and_bool, input_type, primitive->name(), "input");
  CheckType(common_valid_type_ids_with_complex_and_bool, other_type, primitive->name(), "other");

  auto out_type = kTypeUnknown;
  auto input_shape = input_infos[kIndex0]->GetShape();
  auto other_shape = input_infos[kIndex1]->GetShape();

  if (MS_UNLIKELY(input_infos[kIndex0]->IsDynamicRank() || input_infos[kIndex1]->IsDynamicRank())) {
    MS_LOG(DEBUG) << "For '" << primitive->name()
                  << "', input or other is dynamic rank, if they are 0-D tensor after compilation, "
                  << "we might get a error output type.";
  }

  auto is_input_scalar = input_shape.empty();
  auto is_other_scalar = other_shape.empty();

  if (is_input_scalar && !is_other_scalar) {
    out_type = AddSubScalarPromoteType(primitive->name(), other_type, input_type, alpha_type);
  } else if (!is_input_scalar && is_other_scalar) {
    out_type = AddSubScalarPromoteType(primitive->name(), input_type, other_type, alpha_type);
  } else {
    out_type = AddSubExtPromoteType(primitive->name(), input_type, other_type, alpha_type);
  }

  return {out_type};
}
}  // namespace ops
}  // namespace mindspore
