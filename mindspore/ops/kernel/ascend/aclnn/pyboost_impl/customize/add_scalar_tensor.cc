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

#include "kernel/ascend/aclnn/pyboost_impl/customize/add_scalar_tensor.h"
#include <memory>
#include <set>
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/op_register.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace add_scalar_tensor_impl {
void AddScalarTensorAscendCall(const std::shared_ptr<OpRunner> &op, const ScalarPtr &input_scalar,
                               const TensorPtr &other_tensor, const ScalarPtr &alpha_scalar) {
  auto input_tensor = PyBoostUtils::ScalarToTensor(input_scalar);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor, other_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, other_tensor, alpha_scalar]() {
      MS_LOG(DEBUG) << "Run device task AddScalarTensor start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_tensor, other_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      LAUNCH_ACLNN(aclnnAdd, device_context, op->stream_id(), input_tensor, other_tensor, alpha_scalar, outputs[0]);
      MS_LOG(DEBUG) << "Run device task AddScalarTensor end";
    }));
}

void AddScalarTensorV3AscendCall(const std::shared_ptr<OpRunner> &op, const ScalarPtr &input_scalar,
                                 const TensorPtr &other_tensor, const ScalarPtr &alpha_scalar) {
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), other_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, input_scalar, other_tensor, alpha_scalar]() {
      MS_LOG(DEBUG) << "Run device task AddScalarTensorV3 start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, other_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      LAUNCH_ACLNN(aclnnAddV3, device_context, op->stream_id(), input_scalar, other_tensor, alpha_scalar, outputs[0]);
      MS_LOG(DEBUG) << "Run device task AddScalarTensorV3 end";
    }));
}
}  // namespace add_scalar_tensor_impl

tensor::TensorPtr AddScalarTensorAscendCustomize(const std::shared_ptr<OpRunner> &op, const ScalarPtr &input_scalar,
                                                 const TensorPtr &other_tensor, const ScalarPtr &alpha_scalar) {
  MS_EXCEPTION_IF_NULL(input_scalar);
  MS_EXCEPTION_IF_NULL(other_tensor);
  MS_EXCEPTION_IF_NULL(alpha_scalar);
  OpRunner::InferOpOutput(op, input_scalar, other_tensor, alpha_scalar);
  auto input_scalar_real = ops::FetchRealScalar(input_scalar);
  auto alpha_scalar_real = ops::FetchRealScalar(alpha_scalar);

  static const std::set<TypeId> addv3_supported_dtypes = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16,
                                                          kNumberTypeInt8, kNumberTypeInt32};

  static const auto has_add_v3 = mindspore::device::ascend::GetOpApiFunc("aclnnAddV3GetWorkspaceSize") != nullptr;
  if (has_add_v3) {
    auto other_tensor_dtype = other_tensor->Dtype()->type_id();
    if (addv3_supported_dtypes.find(other_tensor_dtype) != addv3_supported_dtypes.end()) {
      add_scalar_tensor_impl::AddScalarTensorV3AscendCall(op, input_scalar_real, other_tensor, alpha_scalar_real);
    } else {
      MS_LOG(INFO) << "For AddScalarTensor, aclnnAddV3 does not support dtype " << TypeIdToString(other_tensor_dtype)
                   << " right now, use aclnnAdd instead";
      add_scalar_tensor_impl::AddScalarTensorAscendCall(op, input_scalar_real, other_tensor, alpha_scalar_real);
    }
  } else {
    add_scalar_tensor_impl::AddScalarTensorAscendCall(op, input_scalar_real, other_tensor, alpha_scalar_real);
  }
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
