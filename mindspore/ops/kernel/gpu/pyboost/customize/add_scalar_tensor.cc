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

#include "mindspore/ops/kernel/gpu/pyboost/customize/add_scalar_tensor.h"
#include <memory>
#include <vector>
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "primitive/auto_generate/gen_ops_primitive_a.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
void AddScalarTensorGPUCall(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                            const TensorPtr &other_tensor, const ScalarPtr &alpha,
                            const std::vector<AbstractBasePtr> &input_abs) {
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor, other_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, other_tensor, alpha, input_abs]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      const auto primitive = std::make_shared<Primitive>(prim::kPrimAddExt->name());
      MS_EXCEPTION_IF_NULL(primitive);

      PyBoostUtils::MallocOpInputs(device_context, input_tensor, other_tensor);
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      const auto &input_address_info =
        PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), input_abs, input_tensor, other_tensor, alpha);
      const auto &output_address_info =
        PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);

      PyBoostUtils::LaunchKernel(primitive, device_context, input_address_info, output_address_info, op->stream_id());

      auto sync = runtime::RuntimeConf::GetInstance()->launch_blocking();
      if (sync && !device_context->device_res_manager_->SyncAllStreams()) {
        MS_LOG(EXCEPTION) << "SyncStream failed for op " << primitive->name();
      }
    }));
}
}  // namespace

void AddScalarTensorGPUCustomize(const std::shared_ptr<OpRunner> &op, const ScalarPtr &input_scalar,
                                 const TensorPtr &other_tensor, const ScalarPtr &alpha) {
  OpRunner::InferOpOutput(op, input_scalar, other_tensor, alpha);

  // Convert scalar input to 0-d tensor directly (keep scalar's own dtype).
  const auto input_tensor = PyBoostUtils::ScalarToTensor(input_scalar);

  // Use AddExt GPU kernelmod to execute: out = input + alpha * other.
  std::vector<AbstractBasePtr> input_abs{input_tensor->ToAbstract(), other_tensor->ToAbstract(), alpha->ToAbstract()};
  AddScalarTensorGPUCall(op, input_tensor, other_tensor, alpha, input_abs);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
