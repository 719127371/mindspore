# Copyright 2020 Huawei Technologies Co., Ltd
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
"""Generate vm_impl function for math ops"""
import copy
import numpy as np

import mindspore.common.dtype as mstype
from mindspore._c_expression import typing
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as P
from mindspore.ops.auto_generate.gen_ops_prim import SubExt
from mindspore.ops.vm_impl_registry import vm_impl_registry as vm_impl_getters
from .vm_interface import vm
from mindspore.ops.auto_generate.gen_ops_prim import AddExt, SubScalar, Muls, AddScalar


# pylint: disable=unused-argument

@vm_impl_getters.register(P.FloorMod)
def vm_impl_floor_mod(self):
    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        return Tensor(np.mod(x, y))
    return vm_impl

@vm_impl_getters.register(P.FloorMod)
def vm_impl_floormod(self):
    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        return Tensor(np.mod(x, y))

    return vm_impl


@vm_impl_getters.register(P.ZerosLike)
def vm_impl_zeroslike(self):
    def vm_impl(x):
        x = x.asnumpy()
        out = np.zeros_like(x)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Zeros)
def vm_impl_zeros(self):
    def vm_impl(x, y):
        out = np.zeros(x, mstype._dtype_to_nptype(typing.type_id_to_type(y)))  # pylint:disable=protected-access
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Ones)
def vm_impl_ones(self):
    def vm_impl(x, y):
        out = np.ones(x, mstype._dtype_to_nptype(typing.type_id_to_type(y)))  # pylint:disable=protected-access
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Log)
def vm_impl_log(self):
    def vm_impl(x):
        x = x.asnumpy()
        out = np.log(x)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Add)
def vm_impl_tensor_add(self):
    """Generate vm_impl function for TensorAdd."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        return Tensor(np.array(x + y, dtype=x.dtype))

    return vm_impl


@vm_impl_getters.register(AddExt)
def vm_impl_tensor_addext(self):
    """Generate vm_impl function for TensorAddExt."""

    def vm_impl(x, y, alpha=1):
        # NOTE:
        # - Only simulate **tensor + tensor** for AddExt here (no 0-D scalar tensor special cases).
        # It simulates: out = cast(x, promote_dtype) + cast(other, promote_dtype) * cast(alpha, promote_dtype)
        _f32 = mstype.float32
        _f16 = mstype.float16
        _f64 = mstype.float64
        bf16 = mstype.bfloat16
        __s8 = mstype.int8
        __u8 = mstype.uint8
        _s16 = mstype.int16
        _u16 = mstype.uint16
        _s32 = mstype.int32
        _u32 = mstype.uint32
        _s64 = mstype.int64
        _u64 = mstype.uint64
        __b1 = mstype.bool_
        _c64 = mstype.complex64
        c128 = mstype.complex128

        order = [_f32, _f16, _f64, bf16, __s8, __u8, _s16, _u16, _s32, _u32, _s64, _u64, __b1, _c64, c128]
        type2idx = {t: i for i, t in enumerate(order)}
        udef = None
        promote_types_lookup = [
            # _f32  _f16  _f64  bf16  __s8  __u8  _s16  _u16  _s32  _u32  _s64  _u64  __b1  _c64  c128
            [_f32, _f32, _f64, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _c64, c128],  # _f32
            [_f32, _f16, _f64, _f32, _f16, _f16, _f16, _f16, _f16, _f16, _f16, _f16, _f16, _c64, c128],  # _f16
            [_f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, c128, c128],  # _f64
            [_f32, _f32, _f64, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, _c64, c128],  # bf16
            [_f32, _f16, _f64, bf16, __s8, _s16, _s16, udef, _s32, udef, _s64, udef, __s8, _c64, c128],  # __s8
            [_f32, _f16, _f64, bf16, _s16, __u8, _s16, udef, _s32, udef, _s64, udef, __u8, _c64, c128],  # __u8
            [_f32, _f16, _f64, bf16, _s16, _s16, _s16, udef, _s32, udef, _s64, udef, _s16, _c64, c128],  # _s16
            [_f32, _f16, _f64, bf16, udef, udef, udef, _u16, udef, udef, udef, udef, udef, udef, udef],  # _u16
            [_f32, _f16, _f64, bf16, _s32, _s32, _s32, udef, _s32, udef, _s64, udef, _s32, _c64, c128],  # _s32
            [_f32, _f16, _f64, bf16, udef, udef, udef, udef, udef, _u32, udef, udef, udef, udef, udef],  # _u32
            [_f32, _f16, _f64, bf16, _s64, _s64, _s64, udef, _s64, udef, _s64, udef, _s64, _c64, c128],  # _s64
            [_f32, _f16, _f64, bf16, udef, udef, udef, udef, udef, udef, udef, _u64, udef, udef, udef],  # _u64
            [_f32, _f16, _f64, bf16, __s8, __u8, _s16, udef, _s32, udef, _s64, udef, __b1, _c64, c128],  # __b1
            [_c64, _c64, c128, _c64, _c64, _c64, _c64, udef, _c64, udef, _c64, udef, _c64, _c64, c128],  # _c64
            [c128, c128, c128, c128, c128, c128, c128, udef, c128, udef, c128, udef, c128, c128, c128],  # c128
        ]

        x_t = x.dtype
        y_t = y.dtype
        if x_t not in type2idx or y_t not in type2idx:
            raise TypeError(f"Unsupported dtype in vm_impl AddExt: x={x_t}, y={y_t}")
        out_t = promote_types_lookup[type2idx[x_t]][type2idx[y_t]]
        if out_t is None:
            raise TypeError(f"Type implicit conversion between Tensor[{x_t}] and Tensor[{y_t}] is not supported.")

        out_np_dtype = mstype._dtype_to_nptype(out_t)  # pylint:disable=protected-access
        x_np = x.asnumpy().astype(out_np_dtype, copy=False)
        y_np = y.asnumpy().astype(out_np_dtype, copy=False)
        alpha_np = np.array(alpha, dtype=out_np_dtype)
        return Tensor(np.array(x_np + y_np * alpha_np, dtype=out_np_dtype))

    return vm_impl


@vm_impl_getters.register(AddScalar)
def vm_impl_tensor_addscalar(self):
    """Generate vm_impl function for AddScalar (Tensor + Scalar other + Scalar alpha)."""

    def vm_impl(x, other, alpha=1):
        # This vm_impl focuses on correctness of value and dtype behavior for common cases.
        # It simulates: out = cast(x, promote_dtype) + cast(other, promote_dtype) * cast(alpha, promote_dtype)

        def _scalar_dtype(v):
            # Map python/numpy scalar to a MindSpore dtype category (close to frontend scalar typing).
            if isinstance(v, bool):
                return mstype.bool_
            if isinstance(v, int):
                return mstype.int64
            if isinstance(v, float):
                return mstype.float32
            if isinstance(v, complex):
                return mstype.complex128
            if isinstance(v, np.generic):
                return mstype.pytype_to_dtype(v.dtype.type)
            # Fallback: treat as float32 (best effort).
            return mstype.float32

        x_t = x.dtype
        other_t = _scalar_dtype(other)

        # Minimal promote logic aligned with AddSubScalarPromoteType intent:
        # - limited uint tensor + float scalar -> float32
        # - complex scalar promotes to complex (with special complex64/128 rules)
        if other_t == mstype.complex64:
            if x_t in (mstype.complex128, mstype.float64):
                promote_t = mstype.complex128
            else:
                promote_t = mstype.complex64
        elif other_t == mstype.complex128:
            if x_t in (mstype.float16, mstype.float32, mstype.bfloat16, mstype.complex64):
                promote_t = mstype.complex64
            else:
                promote_t = mstype.complex128
        elif other_t == mstype.float32 and x_t in (mstype.uint16, mstype.uint32, mstype.uint64):
            promote_t = mstype.float32
        else:
            # Default: keep tensor dtype (AddScalar primarily follows tensor dtype unless special promote happens).
            promote_t = x_t

        out_np_dtype = mstype._dtype_to_nptype(promote_t)  # pylint:disable=protected-access
        x_np = x.asnumpy().astype(out_np_dtype, copy=False)
        other_np = np.array(other, dtype=out_np_dtype)
        alpha_np = np.array(alpha, dtype=out_np_dtype)
        return Tensor(np.array(x_np + other_np * alpha_np, dtype=out_np_dtype))

    return vm_impl


# pylint: disable=used-before-assignment
@vm_impl_getters.register(P.LogicalNot)
def vm_impl_logical_not(self):
    def vm_impl(x):
        x = x.asnumpy()
        out = vm.logical_not(x)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.MatMul)
def vm_impl_mat_mul(self):
    """Generate vm_impl function for MatMul."""

    def vm_impl(x, w, transpose_a, transpose_b):
        x = x.asnumpy()
        w = w.asnumpy()
        if transpose_a:
            x = x.transpose()
        if transpose_b:
            w = w.transpose()
        z = x @ w
        return Tensor(z)

    return vm_impl


@vm_impl_getters.register(P.AddN)
def vm_impl_addn(self):
    """Generate vm_impl function for AddN."""

    def vm_impl(inputs):
        added = copy.deepcopy(inputs[0].asnumpy())
        for x in inputs[1:]:
            added += x.asnumpy()
        return Tensor(added)

    return vm_impl


@vm_impl_getters.register(P.Neg)
def vm_impl_neg(self):
    """Generate vm_impl function for Neg."""

    def vm_impl(x):
        x = x.asnumpy()
        return Tensor(-x)

    return vm_impl


@vm_impl_getters.register(P.Sub)
def vm_impl_Sub(self):
    """Generate vm_impl function for Sub."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        return Tensor(x - y)

    return vm_impl


@vm_impl_getters.register(SubExt)
def vm_impl_tensor_SubExt(self):
    """Generate vm_impl function for TensorSubExt."""

    def vm_impl(x, y, alpha=1):
        x = x.asnumpy()
        y = y.asnumpy()
        alpha = np.array(alpha, dtype=x.dtype)
        return Tensor(x - y * alpha)

    return vm_impl


@vm_impl_getters.register(P.Mul)
def vm_impl_mul(self):
    """Generate vm_impl function for Mul."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        return Tensor(x * y)
    return vm_impl


@vm_impl_getters.register(Muls)
def vm_impl_muls(self):
    """Generate vm_impl function for Muls."""

    def vm_impl(x, y):
        x = x.asnumpy()
        out = x * y
        return Tensor(np.array(out, x.dtype))

    return vm_impl


@vm_impl_getters.register(P.Conj)
def vm_impl_conj(self):
    """Generate vm_impl function for Conj."""

    def vm_impl(x):
        x = x.asnumpy()
        t = np.conj(x)
        return Tensor(t)

    return vm_impl


@vm_impl_getters.register(P.Square)
def vm_impl_square(self):
    """Generate vm_impl function for Square."""

    def vm_impl(x):
        x = x.asnumpy()
        return Tensor(x * x)

    return vm_impl


@vm_impl_getters.register(P.Sqrt)
def vm_impl_sqrt(self):
    """Generate vm_impl function for Sqrt."""

    def vm_impl(x):
        x = x.asnumpy()
        res = vm.sqrt(x)
        return Tensor(res)

    return vm_impl


@vm_impl_getters.register(P.Pow)
def vm_impl_pow(self):
    """Generate vm_impl function for Pow."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        res = vm.power(x, y)
        return Tensor(res)

    return vm_impl


@vm_impl_getters.register(P.Exp)
def vm_impl_exp(self):
    """Generate vm_impl function for Exp."""

    def vm_impl(x):
        x = x.asnumpy()
        res = vm.exp(x)
        return Tensor(res)

    return vm_impl


@vm_impl_getters.register(P.RealDiv)
def vm_impl_real_div(self):
    """Generate vm_impl function for RealDiv."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        out = x / y
        out = np.array(out, x.dtype)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Div)
def vm_impl_div(self):
    """Generate vm_impl function for Div."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        return Tensor(x / y)

    return vm_impl


@vm_impl_getters.register(P.ReduceMean)
def vm_impl_reduce_mean(self):
    """Generate vm_impl function for ReduceMean."""

    def vm_impl(x, axis, keep_dims):
        x = x.asnumpy()
        out = vm.mean(x, axis)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.ReduceMax)
def vm_impl_reduce_max(self):
    """Generate vm_impl function for ReduceMean."""

    def vm_impl(x, axis):
        x = x.asnumpy()
        if axis == ():
            axis = None
        out = np.amax(x, axis)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Equal)
def vm_impl_equal(self):
    """Generate vm_impl function for Equal."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        out = vm.equal(x, y)
        return Tensor(np.array(out))

    return vm_impl


@vm_impl_getters.register(P.NotEqual)
def vm_impl_not_equal(self):
    """Generate vm_impl function for NotEqual."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        out = vm.not_equal(x, y)
        return Tensor(np.array(out))

    return vm_impl


@vm_impl_getters.register("Greater")
def vm_impl_greater(self):
    """Generate vm_impl function for Greater."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        out = vm.greater(x, y)
        return Tensor(np.array(out))

    return vm_impl


@vm_impl_getters.register(P.Maximum)
def vm_impl_maximum(self):
    """Generate vm_impl function for Maximum."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        out = vm.maximum(x, y)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Minimum)
def vm_impl_minimum(self):
    """Generate vm_impl function for Minimum."""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        out = vm.minimum(x, y)
        return Tensor(out)

    return vm_impl


@vm_impl_getters.register(P.Less)
def vm_impl_less(self):
    """Generate vm_impl function for Less"""

    def vm_impl(x, y):
        x = x.asnumpy()
        y = y.asnumpy()
        out = vm.less(x, y)
        return Tensor(np.array(out))

    return vm_impl


@vm_impl_getters.register(SubScalar)
def vm_impl_SubScalar(self):
    """Generate vm_impl function for SubScalar."""

    def vm_impl(x, y, alpha=1):
        x = x.asnumpy()
        y = np.array(y, dtype=x.dtype)
        alpha = np.array(alpha, dtype=x.dtype)
        return Tensor(np.array(x - alpha * y, dtype=x.dtype))

    return vm_impl
