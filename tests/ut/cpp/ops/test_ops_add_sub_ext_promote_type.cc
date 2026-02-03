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

#include "ops/utils/general_infer_utils.h"
#include <complex>
#include <iostream>
#include <string>
#include <vector>
#include "ir/scalar.h"
#include "ir/tensor_new.h"

namespace mindspore::ops {
namespace {
// -------------------- AddSubExt (tensor + tensor other + scalar alpha) --------------------
// NOTE:
// - For value-infer path, a scalar-tensor (0-d Tensor) input must provide a Tensor ValuePtr.
// - For non-scalar tensors, value can be nullptr and will be created by UT framework.
#define TENSOR_PARAM(shape, type)                                                                                \
  ([](const ShapeVector &shp, TypeId tid) {                                                                      \
    if (shp.empty()) {                                                                                           \
      return InferInfoParam{shp, tid, tensor::from_spec(tid, ShapeVector{}, device::DeviceType::kCPU)};          \
    }                                                                                                            \
    return InferInfoParam{shp, tid, nullptr};                                                                    \
  }(shape, type))
#define FEED_EXT_CASE(gen, in_shape, in_type, other_shape, other_type, alpha_param, out_shape, out_type)     \
  (gen).FeedInputArgs({TENSOR_PARAM(in_shape, in_type), TENSOR_PARAM(other_shape, other_type), alpha_param}) \
    .FeedExpectedOutput({out_shape}, {out_type})

#define FEED_EXT_THROW(gen, in_shape, in_type, other_shape, other_type, alpha_param)                         \
  (gen).FeedInputArgs({TENSOR_PARAM(in_shape, in_type), TENSOR_PARAM(other_shape, other_type), alpha_param}) \
    .CaseShouldThrow()


// -------------------- AddSubScalar (tensor + scalar other + scalar alpha) --------------------
#define SCALAR_PARAM(type, value) InferInfoParam{ShapeVector{}, type, value}
#define FEED_SCALAR_CASE(gen, in_shape, in_type, other_param, alpha_param, out_shape, out_type) \
  (gen).FeedInputArgs({TENSOR_PARAM(in_shape, in_type), other_param, alpha_param})              \
    .FeedExpectedOutput({out_shape}, {out_type})
#define FEED_SCALAR_THROW(gen, in_shape, in_type, other_param, alpha_param) \
  (gen).FeedInputArgs({TENSOR_PARAM(in_shape, in_type), other_param, alpha_param}).CaseShouldThrow()

static inline ValuePtr CreateComplex64Scalar(float real = 1.0f, float imag = 0.0f) {
  return std::make_shared<Complex64Imm>(std::complex<float>(real, imag));
}

GeneralInferParamGenerator prepare_add_sub_ext_generator() {
  GeneralInferParamGenerator generator;
  const auto alpha_i64 = InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(1)};
  const auto alpha_f32 = InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1.0f)};
  const auto alpha_bool = InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(true)};
  const auto alpha_c64 = InferInfoParam{ShapeVector{}, kNumberTypeComplex64, CreateComplex64Scalar(1.0f, 0.0f)};

  // Mixed precision dtype inference cases (tensor + tensor + scalar alpha).
  // NOTE: Focus on promote_type behavior for AddExt/SubExt.
  const ShapeVector kShape{8};

  FEED_EXT_CASE(generator, kShape, kNumberTypeFloat16, kShape, kNumberTypeFloat32, alpha_i64, kShape,
                kNumberTypeFloat32);  // float16 + float32 -> float32
  FEED_EXT_CASE(generator, kShape, kNumberTypeFloat64, kShape, kNumberTypeComplex64, alpha_i64, kShape,
                kNumberTypeComplex128);  // float64 + complex64 -> complex128
  FEED_EXT_CASE(generator, kShape, kNumberTypeBool, kShape, kNumberTypeFloat16, alpha_i64, kShape,
                kNumberTypeFloat16);  // bool + float16 -> float16
  FEED_EXT_CASE(generator, kShape, kNumberTypeInt8, kShape, kNumberTypeUInt8, alpha_i64, kShape,
                kNumberTypeInt16);  // int8 + uint8 -> int16
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt16, kShape, kNumberTypeFloat32, alpha_i64, kShape,
                kNumberTypeFloat32);  // uint16 + float32 -> float32 (limited uint special)
  FEED_EXT_CASE(generator, kShape, kNumberTypeFloat32, kShape, kNumberTypeUInt16, alpha_i64, kShape,
                kNumberTypeFloat32);  // float32 + uint16 -> float32 (limited uint special, symmetric)
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt16, kShape, kNumberTypeFloat32, alpha_f32, kShape,
                kNumberTypeFloat32);  // uint16 + float32 with float alpha should be ok (promote_type is float32)
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt16, kShape, kNumberTypeUInt16, alpha_i64, kShape,
                kNumberTypeUInt16);  // same limited uint allowed in promote stage

  // Broadcast shape should still work while dtype promote follows promote rules.
  const ShapeVector kBroadcastInShape{2, 3};
  const ShapeVector kBroadcastOtherShape{3};
  const ShapeVector kBroadcastOutShape{2, 3};
  FEED_EXT_CASE(generator, kBroadcastInShape, kNumberTypeFloat32, kBroadcastOtherShape, kNumberTypeFloat16, alpha_i64,
                kBroadcastOutShape, kNumberTypeFloat32);  // (2,3)+(3,) -> (2,3), float32+float16 -> float32

  // -------------------- Scalar tensor (shape=()) cases --------------------
  // Test Add/SubExt when one operand is a 0-d Tensor (scalar tensor):
  // - dtype promotion can differ from tensor+tensor
  // - result shape follows broadcasting between (N,...) and ()
  const ShapeVector kScalarTensorShape{};  // scalar tensor shape

  // uint8 tensor + int8 scalar tensor -> uint8 (different from tensor+tensor which promotes to int16)
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt8, kScalarTensorShape, kNumberTypeInt8, alpha_i64, kShape,
                kNumberTypeUInt8);
  // int8 tensor + uint8 scalar tensor -> int8 (different from tensor+tensor which promotes to int16)
  FEED_EXT_CASE(generator, kShape, kNumberTypeInt8, kScalarTensorShape, kNumberTypeUInt8, alpha_i64, kShape,
                kNumberTypeInt8);
  // uint8 tensor + uint16 scalar tensor -> uint8 (tensor+tensor would be promotion-not-supported in torch)
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt8, kScalarTensorShape, kNumberTypeUInt16, alpha_i64, kShape,
                kNumberTypeUInt8);
  // int16 tensor + int32 scalar tensor -> int16 (different from tensor+tensor which promotes to int32)
  FEED_EXT_CASE(generator, kShape, kNumberTypeInt16, kScalarTensorShape, kNumberTypeInt32, alpha_i64, kShape,
                kNumberTypeInt16);

  // Symmetric direction: scalar tensor + tensor should match tensor + scalar tensor.
  FEED_EXT_CASE(generator, kScalarTensorShape, kNumberTypeInt8, kShape, kNumberTypeUInt8, alpha_i64, kShape,
                kNumberTypeUInt8);
  FEED_EXT_CASE(generator, kScalarTensorShape, kNumberTypeUInt8, kShape, kNumberTypeInt8, alpha_i64, kShape,
                kNumberTypeInt8);
  FEED_EXT_CASE(generator, kScalarTensorShape, kNumberTypeUInt16, kShape, kNumberTypeUInt8, alpha_i64, kShape,
                kNumberTypeUInt8);
  FEED_EXT_CASE(generator, kScalarTensorShape, kNumberTypeInt32, kShape, kNumberTypeInt16, alpha_i64, kShape,
                kNumberTypeInt16);

  // Alpha validation should still apply on scalar tensor path:
  // - float alpha cannot work with integral/bool promote_type.
  FEED_EXT_THROW(generator, kShape, kNumberTypeUInt8, kScalarTensorShape, kNumberTypeUInt8, alpha_f32);
  FEED_EXT_THROW(generator, kScalarTensorShape, kNumberTypeUInt8, kShape, kNumberTypeUInt8, alpha_f32);
  // - bool alpha only supported for bool promote_type.
  FEED_EXT_THROW(generator, kShape, kNumberTypeFloat32, kScalarTensorShape, kNumberTypeFloat32, alpha_bool);
  FEED_EXT_THROW(generator, kScalarTensorShape, kNumberTypeFloat32, kShape, kNumberTypeFloat32, alpha_bool);
  // - complex alpha requires complex promote_type.
  FEED_EXT_THROW(generator, kShape, kNumberTypeFloat32, kScalarTensorShape, kNumberTypeFloat32, alpha_c64);
  FEED_EXT_THROW(generator, kScalarTensorShape, kNumberTypeFloat32, kShape, kNumberTypeFloat32, alpha_c64);
  // - complex alpha with complex promote_type should be ok.
  FEED_EXT_CASE(generator, kShape, kNumberTypeComplex64, kScalarTensorShape, kNumberTypeFloat32, alpha_c64, kShape,
                kNumberTypeComplex64);
  FEED_EXT_CASE(generator, kScalarTensorShape, kNumberTypeFloat32, kShape, kNumberTypeComplex64, alpha_c64, kShape,
                kNumberTypeComplex64);

  // Typical PromoteType cases to align with torch.add dtype matrix:
  FEED_EXT_CASE(generator, kShape, kNumberTypeFloat32, kShape, kNumberTypeFloat64, alpha_i64, kShape,
                kNumberTypeFloat64);  // float32 + float64 -> float64
  FEED_EXT_CASE(generator, kShape, kNumberTypeInt32, kShape, kNumberTypeFloat32, alpha_i64, kShape,
                kNumberTypeFloat32);  // int32 + float32 -> float32
  FEED_EXT_CASE(generator, kShape, kNumberTypeFloat32, kShape, kNumberTypeComplex128, alpha_i64, kShape,
                kNumberTypeComplex128);  // float32 + complex128 -> complex128

  // More limited uint + floating cases (torch supports promotion to the floating dtype).
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt16, kShape, kNumberTypeFloat16, alpha_i64, kShape,
                kNumberTypeFloat16);  // uint16 + float16 -> float16 (limited uint special)
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt32, kShape, kNumberTypeFloat32, alpha_i64, kShape,
                kNumberTypeFloat32);  // uint32 + float32 -> float32 (limited uint special)
  FEED_EXT_CASE(generator, kShape, kNumberTypeUInt64, kShape, kNumberTypeFloat64, alpha_i64, kShape,
                kNumberTypeFloat64);  // uint64 + float64 -> float64 (limited uint special)

  // limited uint mixed with non-floating types should throw in infer promote stage.
  FEED_EXT_THROW(generator, kShape, kNumberTypeUInt16, kShape, kNumberTypeInt32, alpha_i64);
  FEED_EXT_THROW(generator, kShape, kNumberTypeUInt32, kShape, kNumberTypeUInt64, alpha_i64);
  FEED_EXT_THROW(generator, kShape, kNumberTypeUInt64, kShape, kNumberTypeBool, alpha_i64);

  // Alpha validation should also be aligned with infer rules.
  // - float alpha cannot work with integral/bool promote_type.
  FEED_EXT_THROW(generator, kShape, kNumberTypeInt32, kShape, kNumberTypeInt32, alpha_f32);
  // - bool alpha only supported for bool promote_type.
  FEED_EXT_THROW(generator, kShape, kNumberTypeFloat32, kShape, kNumberTypeFloat32, alpha_bool);
  // - complex alpha requires complex promote_type.
  FEED_EXT_THROW(generator, kShape, kNumberTypeFloat32, kShape, kNumberTypeFloat32, alpha_c64);
  // - complex alpha with complex promote_type should be ok.
  FEED_EXT_CASE(generator, kShape, kNumberTypeComplex64, kShape, kNumberTypeFloat32, alpha_c64, kShape,
                kNumberTypeComplex64);  // complex64 + float32 -> complex64
  // - float alpha with float promote_type should be ok.
  FEED_EXT_CASE(generator, kShape, kNumberTypeFloat32, kShape, kNumberTypeFloat32, alpha_f32, kShape,
                kNumberTypeFloat32);
  // - bool alpha with bool promote_type should be ok.
  FEED_EXT_CASE(generator, kShape, kNumberTypeBool, kShape, kNumberTypeBool, alpha_bool, kShape, kNumberTypeBool);
  // - complex alpha with complex128 promote_type should be ok (float64 + complex64 -> complex128).
  FEED_EXT_CASE(generator, kShape, kNumberTypeFloat64, kShape, kNumberTypeComplex64, alpha_c64, kShape,
                kNumberTypeComplex128);

  return generator;
}

GeneralInferParamGenerator prepare_add_sub_scalar_generator() {
  GeneralInferParamGenerator generator;
  const auto alpha_i64 = SCALAR_PARAM(kNumberTypeInt64, CreateScalar<int64_t>(1));
  const auto alpha_f32 = SCALAR_PARAM(kNumberTypeFloat32, CreateScalar<float>(1.0f));
  const auto alpha_bool = SCALAR_PARAM(kNumberTypeBool, CreateScalar<bool>(true));
  const auto alpha_c64 = SCALAR_PARAM(kNumberTypeComplex64, CreateComplex64Scalar(1.0f, 0.0f));

  const auto other_i64 = SCALAR_PARAM(kNumberTypeInt64, CreateScalar<int64_t>(1));
  const auto other_f32 = SCALAR_PARAM(kNumberTypeFloat32, CreateScalar<float>(1.0f));
  const auto other_bool = SCALAR_PARAM(kNumberTypeBool, CreateScalar<bool>(true));
  const auto other_c64 = SCALAR_PARAM(kNumberTypeComplex64, CreateComplex64Scalar(1.0f, 0.0f));

  const ShapeVector kShape{8};

  // Special promote paths in AddSubScalarPromoteType:
  // - uint{16,32,64} tensor + float scalar -> float32
  FEED_SCALAR_CASE(generator, kShape, kNumberTypeUInt16, other_f32, alpha_i64, kShape, kNumberTypeFloat32);
  FEED_SCALAR_CASE(generator, kShape, kNumberTypeUInt16, other_f32, alpha_f32, kShape, kNumberTypeFloat32);

  // - complex scalar other -> complex promote (complex128 if input is float64/complex128, else complex64)
  FEED_SCALAR_CASE(generator, kShape, kNumberTypeFloat32, other_c64, alpha_i64, kShape, kNumberTypeComplex64);
  FEED_SCALAR_CASE(generator, kShape, kNumberTypeFloat64, other_c64, alpha_i64, kShape, kNumberTypeComplex128);

  // Alpha validation coverage (should throw):
  // - float alpha cannot work with integral/bool promote_type.
  FEED_SCALAR_THROW(generator, kShape, kNumberTypeInt32, other_i64, alpha_f32);
  // - bool alpha only supported for bool promote_type.
  FEED_SCALAR_THROW(generator, kShape, kNumberTypeFloat32, other_f32, alpha_bool);
  // - complex alpha requires complex promote_type.
  FEED_SCALAR_THROW(generator, kShape, kNumberTypeFloat32, other_f32, alpha_c64);

  // Alpha validation coverage (should pass):
  // - complex alpha with complex promote_type is ok.
  FEED_SCALAR_CASE(generator, kShape, kNumberTypeFloat32, other_c64, alpha_c64, kShape, kNumberTypeComplex64);

  // Keep one "bool path" sanity case (bool tensor + bool scalar + bool alpha -> bool).
  FEED_SCALAR_CASE(generator, kShape, kNumberTypeBool, other_bool, alpha_bool, kShape, kNumberTypeBool);

  return generator;
}

std::vector<GeneralInferParam> prepare_add_sub_ext_params() {
  static auto param_generator = prepare_add_sub_ext_generator();
  return param_generator.Generate();
}

std::vector<GeneralInferParam> prepare_add_sub_scalar_params() {
  static auto param_generator = prepare_add_sub_scalar_generator();
  return param_generator.Generate();
}

class AddSubExtPromoteTypeInferTest : public testing::TestWithParam<GeneralInferParam> {};

TEST_P(AddSubExtPromoteTypeInferTest, MixedPrecisionInfer) {
  const ::testing::TestInfo *test_info = ::testing::UnitTest::GetInstance()->current_test_info();
  const std::string &test_suite_name = test_info->test_suite_name();  // AddExt/AddSubExtPromoteTypeInferTest
  const auto &op_type = test_suite_name.substr(0, test_suite_name.find('/'));

  const auto &param = GetParam();
  const bool expect_throw = param.expect_throw;

  const auto prim = std::make_shared<Primitive>(op_type);
  const auto op_def = GetOpDef(op_type);
  ASSERT_NE(op_def, nullptr) << "OpDef not defined for " << op_type;

  InferInfoPtrList abstract_infos;
  InferInfoPtrList value_infos;
  for (size_t i = 0; i < param.arg_params.size(); ++i) {
    const auto &arg_name = op_def->args_[i].arg_name_;
    abstract_infos.push_back(param_to_abstract_info(param.arg_params[i], op_type, arg_name));
    value_infos.push_back(param_to_value_info(param.arg_params[i], op_type, arg_name));
  }

  const auto &op_func = op_def->func_impl_;
  ASSERT_TRUE(op_func.GeneralInferRegistered()) << "GeneralInfer not registered for " << op_type;

  // Abstract infer.
  try {
    (void)op_func.CheckValidation(prim, abstract_infos);
    const auto &infer_shapes = op_func.InferShape(prim, abstract_infos);
    const auto &infer_types = op_func.InferType(prim, abstract_infos);
    if (expect_throw) {
      FAIL() << "Expected exception, but none was thrown";
    }
    EXPECT_EQ(param.expected_output.shapes, infer_shapes);
    EXPECT_EQ(param.expected_output.types, infer_types);
  } catch (const std::exception &e) {
     if (!expect_throw) {
       FAIL() << "Unexpected exception: " << e.what();
     }
     // Print expected exception message for manual verification.
     std::cerr << "[" << op_type << "][expected_throw][abstract] " << e.what() << std::endl;
  }

  // Value infer.
  try {
    (void)op_func.CheckValidation(prim, value_infos);
    const auto &infer_shapes = op_func.InferShape(prim, value_infos);
    const auto &infer_types = op_func.InferType(prim, value_infos);
    if (expect_throw) {
      FAIL() << "Expected exception, but none was thrown";
    }
    EXPECT_EQ(param.expected_output.shapes, infer_shapes);
    EXPECT_EQ(param.expected_output.types, infer_types);
  } catch (const std::exception &e) {
     if (!expect_throw) {
       FAIL() << "Unexpected exception: " << e.what();
     }
     // Print expected exception message for manual verification.
     std::cerr << "[" << op_type << "][expected_throw][value] " << e.what() << std::endl;
  }
}

INSTANTIATE_TEST_CASE_P(AddExt, AddSubExtPromoteTypeInferTest, testing::ValuesIn(prepare_add_sub_ext_params()));
INSTANTIATE_TEST_CASE_P(AddScalar, AddSubExtPromoteTypeInferTest, testing::ValuesIn(prepare_add_sub_scalar_params()));
}  // namespace
}  // namespace mindspore::ops
