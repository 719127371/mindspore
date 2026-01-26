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

#include "infer/ops_func_impl/add_sub_scalar.h"
#include "include/op_enum.h"
#include "ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
namespace add_sub_scalar_internal {
static inline void CheckAlphaTypeWithPromoteType(const std::string &op_name, TypeId promote_type, TypeId alpha_type,
                                                 TypeId input_type, TypeId other_type) {
  // Floating/complex alpha cannot lead to an integral/bool promoted output; otherwise we would lose information.
  if (IsFloatingType(alpha_type) && (IsIntegralType(promote_type) || IsBoolType(promote_type))) {
    MS_EXCEPTION(TypeError) << "For '" << op_name
                            << "', floating alpha need floating/complex promote_type, but got promote_type "
                            << TypeIdToString(promote_type) << ", input type " << TypeIdToString(input_type)
                            << " and other type " << TypeIdToString(other_type) << ".";
  }
  if (IsComplexType(alpha_type) && (IsIntegralType(promote_type) || IsBoolType(promote_type))) {
    MS_EXCEPTION(TypeError) << "For '" << op_name
                            << "', complex alpha need floating/complex promote_type, but got promote_type "
                            << TypeIdToString(promote_type) << ", input type " << TypeIdToString(input_type)
                            << " and other type " << TypeIdToString(other_type) << ".";
  }
  // Bool alpha is only supported for boolean promote_type.
  if (IsBoolType(alpha_type) && !IsBoolType(promote_type)) {
    MS_EXCEPTION(TypeError) << "For '" << op_name
                            << "', boolean alpha only supported for boolean promote_type, but got promote_type "
                            << TypeIdToString(promote_type) << ", input type " << TypeIdToString(input_type)
                            << " and other type " << TypeIdToString(other_type) << ".";
  }
  // Complex alpha requires complex promote_type (no implicit dropping of imaginary part).
  if (IsComplexType(alpha_type) && !IsComplexType(promote_type)) {
    MS_EXCEPTION(TypeError) << "For '" << op_name << "', complex alpha need complex promote_type, but got promote_type "
                            << TypeIdToString(promote_type) << ", input type " << TypeIdToString(input_type)
                            << " and other type " << TypeIdToString(other_type) << ".";
  }
}
}  // namespace add_sub_scalar_internal

TypeId AddSubScalarPromoteType(const std::string &op_name, TypeId input_type, TypeId other_type, TypeId alpha_type) {
  auto promote_type = kTypeUnknown;
  if (MS_UNLIKELY(IsComplexType(other_type))) {
    if (other_type == kNumberTypeComplex64) {
      if (input_type == kNumberTypeComplex128 || input_type == kNumberTypeFloat64) {
        promote_type = kNumberTypeComplex128;
      } else {
        promote_type = other_type;
      }
    } else {
      if (input_type == kNumberTypeFloat16 || input_type == kNumberTypeFloat32 || input_type == kNumberTypeBFloat16 ||
          input_type == kNumberTypeComplex64) {
        promote_type = kNumberTypeComplex64;
      } else {
        promote_type = other_type;
      }
    }
  } else {
    promote_type = PromoteTensorScalarType(input_type, other_type);
  }

  add_sub_scalar_internal::CheckAlphaTypeWithPromoteType(op_name, promote_type, alpha_type, input_type, other_type);
  return promote_type;
}

ShapeArray AddSubScalarFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  return {input_infos[0]->GetShape()};
}

std::vector<TypeId> AddSubScalarFuncImpl::InferType(const PrimitivePtr &primitive,
                                                    const InferInfoPtrList &input_infos) const {
  auto input_type = input_infos[kIndex0]->GetType();
  auto other_type = input_infos[kIndex1]->GetType();
  auto alpha_type = input_infos[kIndex2]->GetType();

  auto out_type = AddSubScalarPromoteType(primitive->name(), input_type, other_type, alpha_type);
  return {out_type};
}
}  // namespace ops
}  // namespace mindspore
