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

#ifndef MINDSPORE_OPS_INFER_OPS_FRONTEND_FUNC_IMPL_ADD_EXT_UTILS_H_
#define MINDSPORE_OPS_INFER_OPS_FRONTEND_FUNC_IMPL_ADD_EXT_UTILS_H_

#include <cstddef>
#include "mindapi/base/type_id.h"

namespace mindspore {
namespace ops {
void DispatchPromoteTypeByInputOtherAlpha(TypeId promote_type, const void *input, TypeId input_type, const void *other,
                                          TypeId other_type, bool input_is_scalar, bool other_is_scalar,
                                          const void *alpha, TypeId alpha_type, void *result, size_t size);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_OPS_INFER_OPS_FRONTEND_FUNC_IMPL_ADD_EXT_UTILS_H_
