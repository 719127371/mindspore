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
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "ir/anf.h"
#include "ir/dtype/type.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"
#include "ir/value.h"
#include "load_mindir/load_model.h"
#include "proto/mind_ir.pb.h"

namespace mindspore {
namespace {
using AttributeType = mind_ir::AttributeProto_AttributeType;

mind_ir::ModelProto MakeModel() {
  mind_ir::ModelProto model;
  model.set_producer_name("MindSpore");
  model.set_model_version("1.0");
  model.set_ir_version("1.1");
  model.set_mind_ir_version(mind_ir::IR_VERSION);
  auto graph = model.mutable_graph();
  graph->set_name("scalar_attr_form_test");
  auto input = graph->add_input();
  input->set_name("input");
  input->add_tensor()->set_data_type(mind_ir::TensorProto::FLOAT);
  graph->add_output()->set_name("input");
  return model;
}

// A node whose op_type differs from "Constant" is imported as a CNode, whose
// attributes are parsed through GetAttrValueForCNode/SetCNodePrimAttrAndAbstract.
mind_ir::NodeProto *AddCNode(mind_ir::ModelProto *model, const std::string &name) {
  auto graph = model->mutable_graph();
  graph->mutable_output(0)->set_name(name);
  auto node = graph->add_node();
  node->set_op_type("Split");
  node->set_domain(name);
  node->add_input("input");
  node->add_output(name);
  return node;
}

// A node whose op_type is "Constant" is imported as a ValueNode, whose
// attributes are parsed through GetAttrValueForValueNode.
mind_ir::NodeProto *AddValueNode(mind_ir::ModelProto *model, const std::string &name) {
  auto graph = model->mutable_graph();
  graph->mutable_output(0)->set_name(name);
  auto node = graph->add_node();
  node->set_op_type("Constant");
  node->set_domain(name);
  node->add_output(name);
  return node;
}

mind_ir::AttributeProto *AddScalarFormAttr(mind_ir::NodeProto *node, const std::string &name,
                                           const std::string &ref_attr_name, AttributeType type) {
  auto attr = node->add_attribute();
  attr->set_name(name);
  attr->set_ref_attr_name(ref_attr_name);
  attr->set_type(type);
  return attr;
}

FuncGraphPtr LoadModel(const mind_ir::ModelProto &model) {
  const auto data = model.SerializeAsString();
  MindIRLoader loader;
  return loader.LoadMindIR(data.data(), data.size());
}

PrimitivePtr GetPrimitiveOfOutput(const FuncGraphPtr &graph) {
  auto output = graph->output();
  if (output == nullptr) {
    return nullptr;
  }
  auto cnode = output->cast<CNodePtr>();
  if (cnode == nullptr) {
    return nullptr;
  }
  return GetValueNode<PrimitivePtr>(cnode->input(0));
}

// The fields that historically drove the element loop of ObtainCNodeAttrInScalarForm.
struct MismatchedField {
  const char *name;
  std::function<void(mind_ir::AttributeProto *)> fill;
};

const std::vector<MismatchedField> &MismatchedFields() {
  static const std::vector<MismatchedField> fields = {
    {"ints", [](mind_ir::AttributeProto *attr) { attr->add_ints(1); }},
    {"doubles", [](mind_ir::AttributeProto *attr) { attr->add_doubles(1.5); }},
    {"floats", [](mind_ir::AttributeProto *attr) { attr->add_floats(1.5); }},
    {"strings", [](mind_ir::AttributeProto *attr) { attr->add_strings("x"); }},
  };
  return fields;
}
}  // namespace

/// Feature: MindIR scalar-form attribute parsing.
/// Description: Load well-formed multi-value scalar attributes of every supported type on a CNode.
/// Expectation: The attribute values are restored with the declared structure.
TEST(TestMindIRScalarAttrForm, LoadsWellFormedMultiScalarAttrsOnCNode) {
  {
    // INT64 elements live in the ints field.
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_int");
    auto attr = AddScalarFormAttr(node, "axis", "scalar:Tuple[value1,value2]", mind_ir::AttributeProto::INT64);
    attr->add_ints(7);
    attr->add_ints(8);
    auto graph = LoadModel(model);
    ASSERT_NE(graph, nullptr);
    auto prim = GetPrimitiveOfOutput(graph);
    ASSERT_NE(prim, nullptr);
    auto value = prim->GetAttr("axis");
    ASSERT_NE(value, nullptr);
    auto tuple = value->cast<ValueTuplePtr>();
    ASSERT_NE(tuple, nullptr);
    ASSERT_EQ(tuple->size(), 2);
    EXPECT_EQ(GetValue<int64_t>(tuple->value()[0]), 7);
    EXPECT_EQ(GetValue<int64_t>(tuple->value()[1]), 8);
  }
  {
    // STRING elements live in the strings field.
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_str");
    auto attr = AddScalarFormAttr(node, "axis", "scalar:List[value1,value2]", mind_ir::AttributeProto::STRING);
    attr->add_strings("a");
    attr->add_strings("b");
    auto graph = LoadModel(model);
    ASSERT_NE(graph, nullptr);
    auto prim = GetPrimitiveOfOutput(graph);
    ASSERT_NE(prim, nullptr);
    auto value = prim->GetAttr("axis");
    ASSERT_NE(value, nullptr);
    auto list = value->cast<ValueListPtr>();
    ASSERT_NE(list, nullptr);
    ASSERT_EQ(list->size(), 2);
    EXPECT_EQ(GetValue<std::string>(list->value()[0]), "a");
    EXPECT_EQ(GetValue<std::string>(list->value()[1]), "b");
  }
  {
    // FLOAT/DOUBLE/BOOL elements live in floats/doubles/ints.
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_float");
    auto attr = AddScalarFormAttr(node, "f", "scalar:Tuple[value1,value2]", mind_ir::AttributeProto::FLOAT);
    attr->add_floats(1.5);
    attr->add_floats(2.5);
    auto attr_d = AddScalarFormAttr(node, "d", "scalar:Tuple[value1,value2]", mind_ir::AttributeProto::DOUBLE);
    attr_d->add_doubles(3.5);
    attr_d->add_doubles(4.5);
    auto attr_b = AddScalarFormAttr(node, "b", "scalar:List[value1,value2]", mind_ir::AttributeProto::BOOL);
    attr_b->add_ints(1);
    attr_b->add_ints(0);
    auto graph = LoadModel(model);
    ASSERT_NE(graph, nullptr);
    auto prim = GetPrimitiveOfOutput(graph);
    ASSERT_NE(prim, nullptr);
    auto floats = prim->GetAttr("f")->cast<ValueTuplePtr>();
    ASSERT_NE(floats, nullptr);
    ASSERT_EQ(floats->size(), 2);
    EXPECT_FLOAT_EQ(GetValue<float>(floats->value()[0]), 1.5);
    EXPECT_FLOAT_EQ(GetValue<float>(floats->value()[1]), 2.5);
    auto doubles = prim->GetAttr("d")->cast<ValueTuplePtr>();
    ASSERT_NE(doubles, nullptr);
    ASSERT_EQ(doubles->size(), 2);
    EXPECT_DOUBLE_EQ(GetValue<double>(doubles->value()[0]), 3.5);
    EXPECT_DOUBLE_EQ(GetValue<double>(doubles->value()[1]), 4.5);
    auto bools = prim->GetAttr("b")->cast<ValueListPtr>();
    ASSERT_NE(bools, nullptr);
    ASSERT_EQ(bools->size(), 2);
    EXPECT_TRUE(GetValue<bool>(bools->value()[0]));
    EXPECT_FALSE(GetValue<bool>(bools->value()[1]));
  }
  {
    // TENSORS elements describe data types, one per tensor. The stray ints must not
    // extend the element count: indexing tensors with ints_size() read out of bounds.
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_tensor");
    auto attr = AddScalarFormAttr(node, "axis", "scalar:Tuple[value1,value2]", mind_ir::AttributeProto::TENSORS);
    attr->add_tensors()->set_data_type(mind_ir::TensorProto::FLOAT);
    attr->add_tensors()->set_data_type(mind_ir::TensorProto::INT32);
    attr->add_ints(9);
    attr->add_ints(9);
    attr->add_ints(9);
    auto graph = LoadModel(model);
    ASSERT_NE(graph, nullptr);
    auto prim = GetPrimitiveOfOutput(graph);
    ASSERT_NE(prim, nullptr);
    auto value = prim->GetAttr("axis");
    ASSERT_NE(value, nullptr);
    auto tuple = value->cast<ValueTuplePtr>();
    ASSERT_NE(tuple, nullptr);
    ASSERT_EQ(tuple->size(), 2);
    ASSERT_TRUE(tuple->value()[0]->isa<Type>());
    EXPECT_EQ(tuple->value()[0]->cast<TypePtr>()->type_id(), kFloat32->type_id());
    ASSERT_TRUE(tuple->value()[1]->isa<Type>());
    EXPECT_EQ(tuple->value()[1]->cast<TypePtr>()->type_id(), kInt32->type_id());
  }
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: Load a well-formed TENSORS scalar-form attribute on a ValueNode.
/// Expectation: The ValueNode holds a tuple of the declared data types.
TEST(TestMindIRScalarAttrForm, LoadsWellFormedTensorsAttrOnValueNode) {
  auto model = MakeModel();
  auto node = AddValueNode(&model, "v_tensor");
  auto attr = AddScalarFormAttr(node, "dtype", "scalar:Tuple[value1]", mind_ir::AttributeProto::TENSORS);
  attr->add_tensors()->set_data_type(mind_ir::TensorProto::FLOAT);
  auto graph = LoadModel(model);
  ASSERT_NE(graph, nullptr);
  auto output = graph->output();
  ASSERT_NE(output, nullptr);
  auto value_node = output->cast<ValueNodePtr>();
  ASSERT_NE(value_node, nullptr);
  auto tuple = value_node->value()->cast<ValueTuplePtr>();
  ASSERT_NE(tuple, nullptr);
  ASSERT_EQ(tuple->size(), 1);
  ASSERT_TRUE(tuple->value()[0]->isa<Type>());
  EXPECT_EQ(tuple->value()[0]->cast<TypePtr>()->type_id(), kFloat32->type_id());
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: A TENSORS-type attribute with empty tensors but a non-empty scalar field was
///               historically indexed with the size of that scalar field, reading past the
///               tensors field (out-of-bounds abort / read).
/// Expectation: Loading fails for the ValueNode instead of going out of bounds.
TEST(TestMindIRScalarAttrForm, RejectsTensorsAttrWithoutTensorsOnValueNode) {
  for (const auto &field : MismatchedFields()) {
    SCOPED_TRACE(field.name);
    auto model = MakeModel();
    auto node = AddValueNode(&model, "v_bad");
    auto attr = AddScalarFormAttr(node, "dtype", "scalar:Tuple[value1]", mind_ir::AttributeProto::TENSORS);
    field.fill(attr);
    auto graph = LoadModel(model);
    EXPECT_EQ(graph, nullptr);
  }
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: The same mismatched attribute on a CNode is rejected as an invalid attribute,
///               matching the existing behavior of SetCNodePrimAttrAndAbstract for invalid
///               attributes, instead of aborting the process.
/// Expectation: The load is rejected and no malformed attribute is attached.
TEST(TestMindIRScalarAttrForm, RejectsTensorsAttrWithoutTensorsOnCNode) {
  for (const auto &field : MismatchedFields()) {
    SCOPED_TRACE(field.name);
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_bad");
    auto attr = AddScalarFormAttr(node, "axis", "scalar:Tuple[value1]", mind_ir::AttributeProto::TENSORS);
    field.fill(attr);
    auto graph = LoadModel(model);
    EXPECT_EQ(graph, nullptr);
  }
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: Mirror of the reported PoC: ref_attr_name "scalarx", type TENSORS, empty
///               tensors and 8192 ints, carried by a REF:: CNode attribute.
/// Expectation: The process survives and the load is rejected instead of aborting.
TEST(TestMindIRScalarAttrForm, RejectsReportedPocShapeOnCNode) {
  auto model = MakeModel();
  auto node = AddCNode(&model, "n_poc");
  auto attr = AddScalarFormAttr(node, "axis", "scalarx", mind_ir::AttributeProto::TENSORS);
  for (int i = 0; i < 8192; ++i) {
    attr->add_ints(1);
  }
  auto graph = LoadModel(model);
  EXPECT_EQ(graph, nullptr);
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: A TENSORS scalar-form attribute whose tensor carries an unsupported
///               data type must not place a null element into the value sequence.
/// Expectation: The attribute is rejected instead of building a poisoned sequence.
TEST(TestMindIRScalarAttrForm, RejectsTensorsAttrWithUnsupportedDataType) {
  {
    auto model = MakeModel();
    auto node = AddValueNode(&model, "v_undef");
    auto attr = AddScalarFormAttr(node, "dtype", "scalar:Tuple[value1]", mind_ir::AttributeProto::TENSORS);
    attr->add_tensors()->set_data_type(mind_ir::TensorProto::UNDEFINED);
    auto graph = LoadModel(model);
    EXPECT_EQ(graph, nullptr);
  }
  {
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_undef");
    auto attr = AddScalarFormAttr(node, "axis", "scalar:Tuple[value1]", mind_ir::AttributeProto::TENSORS);
    attr->add_tensors()->set_data_type(mind_ir::TensorProto::UNDEFINED);
    auto graph = LoadModel(model);
    EXPECT_EQ(graph, nullptr);
  }
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: An attribute with an unsupported declared type must not place null elements
///               into the value map either.
/// Expectation: The attribute is rejected instead of building a poisoned sequence.
TEST(TestMindIRScalarAttrForm, RejectsUnsupportedScalarTypeAttr) {
  {
    auto model = MakeModel();
    auto node = AddValueNode(&model, "v_undef_type");
    auto attr = AddScalarFormAttr(node, "dtype", "scalar:Tuple[value1]", mind_ir::AttributeProto::UNDEFINED);
    attr->add_ints(1);
    auto graph = LoadModel(model);
    EXPECT_EQ(graph, nullptr);
  }
  {
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_undef_type");
    auto attr = AddScalarFormAttr(node, "axis", "scalar:Tuple[value1]", mind_ir::AttributeProto::UNDEFINED);
    attr->add_ints(1);
    auto graph = LoadModel(model);
    EXPECT_EQ(graph, nullptr);
  }
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: Values stored in a repeated field that does not match the declared type are
///               ignored; only the matching field may describe the elements.
/// Expectation: The attribute is loaded from its own field and the model still loads.
TEST(TestMindIRScalarAttrForm, IgnoresValuesStoredInMismatchedField) {
  auto model = MakeModel();
  auto node = AddCNode(&model, "n_mixed");
  auto attr = AddScalarFormAttr(node, "axis", "scalar:List[value1]", mind_ir::AttributeProto::STRING);
  attr->add_strings("a");
  attr->add_ints(1);
  attr->add_ints(2);
  auto graph = LoadModel(model);
  ASSERT_NE(graph, nullptr);
  auto prim = GetPrimitiveOfOutput(graph);
  ASSERT_NE(prim, nullptr);
  auto value = prim->GetAttr("axis");
  ASSERT_NE(value, nullptr);
  auto list = value->cast<ValueListPtr>();
  ASSERT_NE(list, nullptr);
  ASSERT_EQ(list->size(), 1);
  EXPECT_EQ(GetValue<std::string>(list->value()[0]), "a");
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: An attribute whose declared type is scalar but whose matching element field is
///               empty carries no element at all, even if other repeated fields are populated.
/// Expectation: The CNode attribute is dropped with an error log instead of indexing the empty
///               field; the ValueNode fails the load instead of registering a missing node.
TEST(TestMindIRScalarAttrForm, HandlesAttrWithEmptyElementSet) {
  {
    auto model = MakeModel();
    auto node = AddCNode(&model, "n_empty");
    auto attr = AddScalarFormAttr(node, "axis", "scalar:Tuple[value1]", mind_ir::AttributeProto::INT64);
    attr->add_strings("x");
    auto graph = LoadModel(model);
    ASSERT_NE(graph, nullptr);
    auto prim = GetPrimitiveOfOutput(graph);
    ASSERT_NE(prim, nullptr);
    EXPECT_EQ(prim->GetAttr("axis"), nullptr);
  }
  {
    auto model = MakeModel();
    auto node = AddValueNode(&model, "v_empty");
    auto attr = AddScalarFormAttr(node, "dtype", "scalar:Tuple[value1]", mind_ir::AttributeProto::INT64);
    attr->add_strings("x");
    auto graph = LoadModel(model);
    EXPECT_EQ(graph, nullptr);
  }
}

/// Feature: MindIR scalar-form attribute parsing.
/// Description: A ref_attr_name that expects more elements than the attribute provides must
///               not attach a null value to the primitive.
/// Expectation: The load is rejected instead of storing a null ValuePtr.
TEST(TestMindIRScalarAttrForm, RejectsAttrWhenRefNameExpectsMissingElements) {
  auto model = MakeModel();
  auto node = AddCNode(&model, "n_short");
  auto attr = AddScalarFormAttr(node, "axis", "scalar:Tuple[value1,value2]", mind_ir::AttributeProto::INT64);
  attr->add_ints(7);
  auto graph = LoadModel(model);
  EXPECT_EQ(graph, nullptr);
}
}  // namespace mindspore
