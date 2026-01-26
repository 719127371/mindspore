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
#include "mindspore/ops/kernel/ascend/aclnn/kernel_mod_impl/customize/add_scalar_tensor_aclnn_kernel.h"
#include <vector>
#include <memory>
#include <set>
#include "ir/tensor.h"
#include "kernel/ascend/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
namespace add_scalar_tensor {
void AddScalarTensorAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
  if (has_add_v3_) {
    static const std::set<TypeId> addv3_supported_dtypes = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16,
                                                            kNumberTypeInt8, kNumberTypeInt32};
    auto other_tensor_dtype = inputs[kIndex1]->dtype_id();
    if (addv3_supported_dtypes.find(other_tensor_dtype) != addv3_supported_dtypes.end()) {
      op_type_ = std::move("aclnnAddV3");
      use_add_v3_ = true;
    } else {
      MS_LOG(INFO) << "For AddScalarTensor, aclnnAddV3 does not support dtype " << TypeIdToString(other_tensor_dtype)
                   << " right now, use aclnnAdd instead";
      op_type_ = std::move("aclnnAdd");
      use_add_v3_ = false;
    }
  } else {
    op_type_ = std::move("aclnnAdd");
    use_add_v3_ = false;
  }

  auto alpha_scalar = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex2]);

  if (use_add_v3_) {
    auto input_scalar = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex0]);
    GetWorkspaceForResize(input_scalar, inputs[kIndex1], alpha_scalar, outputs[kIndex0]);
  } else {
    GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], alpha_scalar, outputs[kIndex0]);
  }
}

bool AddScalarTensorAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &workspace,
                                   const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);

  auto alpha_scalar = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex2]);
  if (use_add_v3_) {
    auto input_scalar = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex0]);
    RunOp(stream_ptr, workspace, input_scalar, inputs[kIndex1], alpha_scalar, outputs[kIndex0]);
  } else {
    RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], alpha_scalar, outputs[kIndex0]);
  }

  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AddScalarTensor, AddScalarTensorAscend);
}  // namespace add_scalar_tensor
}  // namespace kernel
}  // namespace mindspore
