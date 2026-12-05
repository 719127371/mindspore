# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Contract tests for the MSAdapter ``torch._ops`` compatibility surface."""

# These contract tests must inspect the private attributes that carry the qualified name and the
# per-overload table: they are the observable state the parity layer promises to preserve, so there
# is no public accessor to assert through. Suppressing the check is scoped to this test module.
# pylint: disable=protected-access

import pytest

# In the installed package ``msadapter`` lives inside MindSpore and is not importable at top
# level until the namespace entry has registered the alias. With the source tree on PYTHONPATH
# (no such namespace) the entry is absent and the top-level import below is the entry instead.
# Both branches are reached in practice: the first in an installed environment, the second when
# the frontend is taken from the source tree.
try:
    from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
except ImportError:
    pass

import msadapter._ops as msa_ops
from msadapter._ops import OpOverload, OpOverloadPacket


def get_op_name(func):
    """Mirror the dispatch order of HyperParallel's ``get_op_name`` helper."""
    if hasattr(func, "__name__"):
        return func.__name__
    if isinstance(func, OpOverload):
        return func.name().split("::")[-1].split(".")[0]
    if isinstance(func, OpOverloadPacket):
        return func.name().split("::")[-1]
    raise TypeError(f"Unsupported callable type: {type(func)!r}")


def test_ops_exports_both_classes():
    """
    Feature: torch._ops exports.
    Description: Import OpOverload and OpOverloadPacket from msadapter._ops and inspect __all__.
    Expectation: Both names resolve to classes and are listed in __all__.
    """
    assert msa_ops.OpOverload is OpOverload
    assert msa_ops.OpOverloadPacket is OpOverloadPacket
    assert isinstance(OpOverload, type)
    assert isinstance(OpOverloadPacket, type)
    assert msa_ops.__all__ == ["OpOverload", "OpOverloadPacket"]


@pytest.mark.parametrize("qualified_name,expected_name,expected_full,expected_str", [
    ("aten::add.Tensor", "add.Tensor", "aten::add.Tensor", "aten.add.Tensor"),
    ("aten::add", "add.default", "aten::add", "aten.add.default"),
    (None, "unknown.default", "unknown::unknown.default", "unknown.unknown.default"),
])
def test_op_overload_names(qualified_name, expected_name, expected_full, expected_str):
    """
    Feature: OpOverload naming.
    Description: Build an OpOverload from a qualified name and read __name__, name() and str().
    Expectation: The overload name, qualified name and dotted form match the expectation.
    """
    overload = OpOverload(qualified_name)
    assert isinstance(overload.__name__, str)
    assert overload.__name__ == expected_name
    assert callable(overload.name)
    assert overload.name() == expected_full
    assert str(overload) == expected_str


def test_op_overload_packet_names():
    """
    Feature: OpOverloadPacket naming.
    Description: Build a packet with an explicit overload list and inspect its textual forms.
    Expectation: The bare op name, dotted name, repr and overload names match torch 2.13.0.
    """
    packet = OpOverloadPacket("aten::add", overload_names=["", "Tensor"])
    assert packet.__name__ == "add"
    assert str(packet) == "aten.add"
    assert repr(packet) == "<OpOverloadPacket(op='aten.add')>"
    assert packet.overloads() == ["default", "Tensor"]
    assert not hasattr(packet, "name")


@pytest.mark.parametrize("qualified_name", ["add", "add.Tensor"])
def test_names_without_namespace_never_start_with_a_dot(qualified_name):
    """
    Feature: OpOverload and OpOverloadPacket naming.
    Description: Build both classes from a name that lacks the ``"<namespace>::"`` prefix.
    Expectation: The dotted forms carry the ``unknown`` namespace instead of an empty one, so
        ``str()`` never starts with a dot.
    """
    overload = OpOverload(qualified_name)
    packet = OpOverloadPacket(qualified_name)
    assert str(overload).startswith("unknown.")
    assert str(packet) == "unknown.add"
    assert repr(packet) == "<OpOverloadPacket(op='unknown.add')>"
    assert not str(overload).startswith(".")
    assert not str(packet).startswith(".")


def test_op_overload_packet_defaults_to_empty_overloads():
    """
    Feature: OpOverloadPacket defaults.
    Description: Build a packet without an op and without overload names.
    Expectation: The overload list is empty and the packet never exposes a name attribute.
    """
    packet = OpOverloadPacket("aten::add")
    assert packet._qualified_op_name == "aten::add"
    assert packet._op is None
    assert packet._overload_names == []
    assert packet.overloads() == []
    assert not hasattr(packet, "name")


def test_op_overload_and_packet_are_peers():
    """
    Feature: OpOverload identity checks.
    Description: Check isinstance relationships between OpOverload and OpOverloadPacket.
    Expectation: Neither class is a subclass of the other and isinstance is True only for the matching class.
    """
    overload = OpOverload("aten::add.Tensor")
    packet = OpOverloadPacket("aten::add")
    assert not issubclass(OpOverload, OpOverloadPacket)
    assert not issubclass(OpOverloadPacket, OpOverload)
    assert isinstance(overload, OpOverload)
    assert not isinstance(overload, OpOverloadPacket)
    assert isinstance(packet, OpOverloadPacket)
    assert not isinstance(packet, OpOverload)


def test_get_op_name_equivalent_dispatch():
    """
    Feature: HyperParallel get_op_name.
    Description: Apply the get_op_name dispatch order to both compatibility objects.
    Expectation: The __name__ branch wins and returns the torch-compatible non-empty names.
    """
    overload = OpOverload("aten::add.Tensor")
    packet = OpOverloadPacket("aten::add", overload_names=["Tensor"])
    overload_name = get_op_name(overload)
    packet_name = get_op_name(packet)
    assert isinstance(overload_name, str) and overload_name
    assert isinstance(packet_name, str) and packet_name
    assert overload_name == "add.Tensor"
    assert packet_name == "add"


def test_objects_are_hashable_by_identity():
    """
    Feature: dict keys.
    Description: Use OpOverload and OpOverloadPacket instances as dictionary keys.
    Expectation: Lookups succeed and distinct instances stay distinct keys even for equal names.
    """
    overload = OpOverload("aten::add.Tensor")
    other_overload = OpOverload("aten::add.Tensor")
    packet = OpOverloadPacket("aten::add")
    other_packet = OpOverloadPacket("aten::add")
    mapping = {overload: "overload", packet: "packet"}
    assert mapping[overload] == "overload"
    assert mapping[packet] == "packet"
    assert isinstance(hash(overload), int)
    assert isinstance(hash(packet), int)
    assert len({overload, other_overload}) == 2
    assert len({packet, other_packet}) == 2


def test_call_without_bound_op_raises_not_implemented():
    """
    Feature: unbound dispatch.
    Description: Call an OpOverload and an OpOverloadPacket that have no bound op.
    Expectation: Both raise NotImplementedError naming the object being called.
    """
    overload = OpOverload("aten::add.Tensor")
    packet = OpOverloadPacket("aten::add")
    with pytest.raises(NotImplementedError, match="OpOverload aten::add.Tensor is not implemented"):
        overload(1, 2)
    with pytest.raises(NotImplementedError, match="OpOverloadPacket aten::add is not implemented"):
        packet(1, 2)


def test_call_forwards_to_bound_op():
    """
    Feature: bound dispatch.
    Description: Call both objects after binding a Python callable as their op.
    Expectation: Positional and keyword arguments are forwarded to the bound callable.
    """
    def add(x, y=1):
        return x + y

    overload = OpOverload("aten::add.Tensor", add)
    packet = OpOverloadPacket("aten::add", add, ["Tensor"])
    assert overload(1, 2) == 3
    assert overload(1, y=5) == 6
    assert packet(2, y=3) == 5


def test_constructor_signature_is_unchanged():
    """
    Feature: constructor compatibility.
    Description: Build both classes with positional and keyword arguments and inspect stored attributes.
    Expectation: The legacy signature and the _qualified_name/_op attributes are preserved.
    """
    def op(*args, **kwargs):
        return (args, kwargs)

    positional = OpOverload("aten::add.Tensor", op)
    keyword = OpOverload(qualified_name="aten::add.Tensor", op=op)
    default = OpOverload()
    for overload in (positional, keyword):
        assert overload._qualified_name == "aten::add.Tensor"
        assert overload._op is op
    assert default._qualified_name is None
    assert default._op is None
    assert isinstance(default.__name__, str)

    packet_positional = OpOverloadPacket("aten::add", op, ["Tensor"])
    packet_keyword = OpOverloadPacket(qualified_op_name="aten::add", op=op, overload_names=["Tensor"])
    for packet in (packet_positional, packet_keyword):
        assert packet._qualified_op_name == "aten::add"
        assert packet._op is op
        assert packet.overloads() == ["Tensor"]


def test_torch_proxy_exposes_the_same_classes():
    """
    Feature: torch proxy.
    Description: Import torch and torch._ops after msadapter installed its torch proxy.
    Expectation: torch._ops provides the very same OpOverload and OpOverloadPacket class objects.
    """
    import torch
    import torch._ops

    from torch._ops import OpOverload as TorchOpOverload, OpOverloadPacket as TorchOpOverloadPacket

    assert torch._ops.OpOverload is OpOverload
    assert torch._ops.OpOverloadPacket is OpOverloadPacket
    assert TorchOpOverload is OpOverload
    assert TorchOpOverloadPacket is OpOverloadPacket
