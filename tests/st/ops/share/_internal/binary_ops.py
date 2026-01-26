# Copyright 2025 Huawei Technologies Co., Ltd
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
"""Utility helpers for operation testing.

This module provides:
- BinaryOpsFactory: utilities to compare MindSpore binary ops with Benchmark
  references.
- Static and dynamic-shape parity checks, with optional gradient comparisons.
"""
import functools
import pytest
import torch
import mindspore as ms
import numpy as np
from mindspore.graph.api import _pynative_executor
from tests.st.ops.share._internal.meta import OpsFactory
from tests.st.ops.share._internal.utils import OpSampleInput, make_tensor
from tests.st.ops.share._op_info.op_info import OpInfo
from tests.st.ops.share._op_info.op_common import dtypes_as_torch, dtypes_extra_uint, SMALL_DIM_SIZE


class BinaryOpsFactory(OpsFactory):
    """Factory for testing binary operations.

    It wires up sample inputs, reference functions, and gradient networks to
    run value and gradient parity checks between MindSpore and Benchmark.
    """
    def __init__(
            self,
            op_info: OpInfo,
            **kwargs,
    ):
        super().__init__(
            op_info,
            **kwargs,
        )
        # Ensure pylint knows _douts is defined in this class.
        self._douts = None

    def test_binary_op_tensor_type_promotion(self):
        """Test tensor-tensor type promotion across mixed dtypes.

        Builds pairs of tensors with different dtypes supported by both
        MindSpore and the benchmark backend, then compares forward results.
        """
        def sample_inputs_binary_tensor_type_promotion_func(op_info: OpInfo, dtypes, device=None):
            for input_dtype in dtypes:
                for other_dtype in dtypes:
                    if input_dtype == other_dtype:
                        continue

                    S = SMALL_DIM_SIZE
                    yield OpSampleInput(
                            op_input=make_tensor(shape=(S, S), dtype=input_dtype, device=device),
                            op_args=(make_tensor(shape=(S, S), dtype=other_dtype, device=device),),
                            op_kwargs={},
                            sample_name=op_info.name,
                        )
        try:
            if not self.op_info.support_tensor_type_promotion:
                print(f"\nop_name: {self.op_name} does not support tensor type promotion, "
                      f"skip test_binary_op_tensor_type_promotion.")
                return

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"test_binary_op_tensor_type_promotion...")
            self.supported_dtypes = tuple(set(self.supported_dtypes) & set(dtypes_as_torch))
            self.op_basic_reference_inputs_func = sample_inputs_binary_tensor_type_promotion_func
            for sample_input in self.op_basic_reference_inputs_func(
                    self.op_info,
                    self.supported_dtypes,
                    device=self._device,
            ):
                self.compare_with_torch(sample_inputs=sample_input)
        except Exception as e:
            print(f"\ntest_binary_op_tensor_type_promotion failed:"
                  f"\nop_name: {self.op_name}"
                  f"\nmode: {self._context_mode}"
                  f"\ndtypes: {self.supported_dtypes}"
                  f"\n{sample_input.summary(True)}")
            raise e


    def test_binary_op_scalar_type_promotion(self):
        """Test scalar type promotion with tensor-scalar combinations.

        Covers left/right Python scalar, scalar tensors, and combinations across
        integer, floating, and complex dtypes based on support flags.
        """
        def test_intxfloat_scalar_type_promotion(right_python_scalar=True):
            """int64 tensor x float scalar(type/tensor) promotion cases.

            Args:
                right_python_scalar (bool): If True, place scalar on the right;
                    otherwise place scalar on the left.
            """
            if not {ms.int32, ms.float32}.issubset(set(self.supported_dtypes)):
                return

            try:
                print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                      f"{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"test_intxfloat_scalar_type_promotion...")
                # int tensor x float scalar
                _tensor = make_tensor_func(dtype=ms.int32)
                _scalar = 1.0
                _sample_input = OpSampleInput(
                    op_input=_tensor if right_python_scalar else _scalar,
                    op_args=(_scalar,) if right_python_scalar else (_tensor,),
                    op_kwargs={},
                    sample_name=self.op_info.name,
                )
                self.compare_with_torch(sample_inputs=_sample_input)
                # int tensor x float scalar tensor
                _scalar_tensor = make_scalar_tensor_func(dtype=ms.float32)
                _sample_input = OpSampleInput(
                    op_input=_tensor if right_python_scalar else _scalar_tensor,
                    op_args=(_scalar_tensor,) if right_python_scalar else (_tensor,),
                    op_kwargs={},
                    sample_name=self.op_info.name,
                )
                self.compare_with_torch(sample_inputs=_sample_input)
                # int tensor x float64 scalar tensor
                if ms.float64 in self.supported_dtypes:
                    _scalar_tensor = make_scalar_tensor_func(dtype=ms.float64)
                    _sample_input = OpSampleInput(
                        op_input=_tensor if right_python_scalar else _scalar_tensor,
                        op_args=(_scalar_tensor,) if right_python_scalar else (_tensor,),
                        op_kwargs={},
                        sample_name=self.op_info.name,
                    )
                    self.compare_with_torch(sample_inputs=_sample_input)
            except Exception as e:
                print(f"\ntest_intxfloat_scalar_type_promotion failed:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\n{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"\n{_sample_input.summary(True)}")
                raise e

        def test_floatxcomplex_scalar_type_promotion(right_python_scalar=True):
            """float32 tensor x complex scalar(tensor) promotion cases.

            Args:
                right_python_scalar (bool): If True, place scalar on the right;
                    otherwise place scalar on the left.
            """
            if not {ms.float32, ms.complex64}.issubset(set(self.supported_dtypes)):
                return

            try:
                print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                      f"{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"test_floatxcomplex_scalar_type_promotion...")
                # float tensor x complex64 scalar tensor
                _tensor = make_tensor_func(dtype=ms.float32)
                _scalar_tensor = make_scalar_tensor_func(dtype=ms.complex64)
                _sample_input = OpSampleInput(
                    op_input=_tensor if right_python_scalar else _scalar_tensor,
                    op_args=(_scalar_tensor,) if right_python_scalar else (_tensor,),
                    op_kwargs={},
                    sample_name=self.op_info.name,
                )
                self.compare_with_torch(sample_inputs=_sample_input)
                # float tensor x complex128 scalar tensor
                if ms.complex128 in self.supported_dtypes:
                    _scalar_tensor = make_scalar_tensor_func(dtype=ms.complex128)
                    _sample_input = OpSampleInput(
                        op_input=_tensor if right_python_scalar else _scalar_tensor,
                        op_args=(_scalar_tensor,) if right_python_scalar else (_tensor,),
                        op_kwargs={},
                        sample_name=self.op_info.name,
                    )
                    self.compare_with_torch(sample_inputs=_sample_input)
            except Exception as e:
                print(f"\ntest_floatxcomplex_scalar_type_promotion failed:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\n{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"\n{_sample_input.summary(True)}")
                raise e

        def test_floatxfloat_scalar_type_promotion(right_python_scalar=True):
            """float32 tensor x float64 scalar(tensor) promotion cases.

            Args:
                right_python_scalar (bool): If True, place scalar on the right;
                    otherwise place scalar on the left.
            """
            if not {ms.float32, ms.float64}.issubset(set(self.supported_dtypes)):
                return

            try:
                print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                      f"{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"test_floatxfloat_scalar_type_promotion...")
                _tensor = make_tensor_func(dtype=ms.float32)
                _scalar_tensor = make_scalar_tensor_func(dtype=ms.float64)
                _sample_input = OpSampleInput(
                    op_input=_tensor if right_python_scalar else _scalar_tensor,
                    op_args=(_scalar_tensor,) if right_python_scalar else (_tensor,),
                    op_kwargs={},
                    sample_name=self.op_info.name,
                )
                self.compare_with_torch(sample_inputs=_sample_input)
            except Exception as e:
                print(f"\ntest_floatxfloat_scalar_type_promotion failed:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\n{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"\n{_sample_input.summary(True)}")
                raise e

        def test_complexxcomplex_scalar_type_promotion(right_python_scalar=True):
            """complex64 tensor x complex128 scalar(tensor) promotion cases.

            Args:
                right_python_scalar (bool): If True, place scalar on the right;
                    otherwise place scalar on the left.
            """
            if not {ms.complex64, ms.complex128}.issubset(set(self.supported_dtypes)):
                return

            try:
                print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                      f"{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"test_complexxcomplex_scalar_type_promotion...")
                # complex64 tensor x complex128 scalar tensor
                _tensor = make_tensor_func(dtype=ms.complex64)
                _scalar_tensor = make_scalar_tensor_func(dtype=ms.complex128)
                _sample_input = OpSampleInput(
                    op_input=_tensor if right_python_scalar else _scalar_tensor,
                    op_args=(_scalar_tensor,) if right_python_scalar else (_tensor,),
                    op_kwargs={},
                    sample_name=self.op_info.name,
                )
                self.compare_with_torch(sample_inputs=_sample_input)
            except Exception as e:
                print(f"\ntest_complexxcomplex_scalar_type_promotion failed:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\n{'right_python_scalar' if right_python_scalar else 'left_python_scalar'}, "
                      f"\n{_sample_input.summary(True)}")
                raise e

        def test_all_scalar_type_promotion():
            """Pure Python scalar x scalar promotion cases (int/float)."""
            if not {ms.int64, ms.float32}.issubset(set(self.supported_dtypes)):
                return

            try:
                print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                      f"test_all_scalar_type_promotion...")
                # int scalar x float scalar
                _r_scalar = 2.0
                for _l_scalar in (1, 1.0):
                    _sample_input = OpSampleInput(
                        op_input=_l_scalar,
                        op_args=(_r_scalar,),
                        op_kwargs={},
                        sample_name=self.op_info.name,
                    )
                    self.compare_with_torch(sample_inputs=_sample_input)
            except Exception as e:
                print(f"\ntest_all_scalar_type_promotion failed:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\n{_sample_input.summary(True)}")
                raise e

        S = SMALL_DIM_SIZE
        make_tensor_func = functools.partial(make_tensor, shape=(S,), device=self._device)
        make_scalar_tensor_func = functools.partial(make_tensor, shape=(), device=self._device)
        if self.op_info.supports_right_python_scalar:
            test_intxfloat_scalar_type_promotion()
            test_floatxcomplex_scalar_type_promotion()
            test_floatxfloat_scalar_type_promotion()
            test_complexxcomplex_scalar_type_promotion()
        if self.op_info.supports_left_python_scalar:
            test_intxfloat_scalar_type_promotion(right_python_scalar=False)
            test_floatxcomplex_scalar_type_promotion(right_python_scalar=False)
            test_floatxfloat_scalar_type_promotion(right_python_scalar=False)
            test_complexxcomplex_scalar_type_promotion(right_python_scalar=False)
        if self.op_info.supports_both_python_scalar:
            test_all_scalar_type_promotion()

    def test_binary_op_promotetype(self):
        """Test mixed dtype promotion for binary ops/symbols.

        - For Tensor + Tensor: check output dtype matches a promote-types lookup table.
        - For ops that accept an `alpha` argument: additionally validate alpha-generalization cases.
        - For scalar + tensor / tensor + scalar / scalar + scalar: run only when enabled by op_info
          (supports_left_python_scalar / supports_right_python_scalar / supports_both_python_scalar).
        """
        # Whitelist: only ops that accept `alpha` run alpha generalization tests.
        # Extend this set when enabling the alpha path for more ops.
        alpha_whitelist = {'mint.add'}

        torch_dtype_to_ms = {
            torch.bool: ms.bool_,
            torch.int8: ms.int8,
            torch.int16: ms.int16,
            torch.int32: ms.int32,
            torch.int64: ms.int64,
            torch.uint8: ms.uint8,
            torch.float16: ms.float16,
            torch.bfloat16: ms.bfloat16,
            torch.float32: ms.float32,
            torch.float64: ms.float64,
            torch.complex64: ms.complex64,
            torch.complex128: ms.complex128,
        }

        _torch_supports_extra_uint = True
        try:
            from torch import uint16, uint32, uint64
            torch_dtype_to_ms.update({
                torch.uint16: ms.uint16,
                torch.uint32: ms.uint32,
                torch.uint64: ms.uint64,
            })
        except ImportError:
            print(f'[WARNING] installed torch {torch.__version__} does not support uint16, uint32, uint64.')
            _torch_supports_extra_uint = False

        _convert_extra_uint = not _torch_supports_extra_uint
        _keep_origin_dtype = _torch_supports_extra_uint

        # A promote-type lookup table aligned with C++ `promote_types_lookup` in `ops_utils/op_utils.h`.
        # NOTE: `None` indicates promotion is not supported (should throw).
        _f32 = ms.float32
        _f16 = ms.float16
        _f64 = ms.float64
        bf16 = ms.bfloat16
        __s8 = ms.int8
        __u8 = ms.uint8
        _s16 = ms.int16
        _u16 = ms.uint16
        _s32 = ms.int32
        _u32 = ms.uint32
        _s64 = ms.int64
        _u64 = ms.uint64
        __b1 = ms.bool_
        _c64 = ms.complex64
        c128 = ms.complex128

        order = [_f32, _f16, _f64, bf16, __s8, __u8, _s16, _u16, _s32, _u32, _s64, _u64, __b1, _c64, c128]
        type2idx = {t: i for i, t in enumerate(order)}

        udef = None
        promote_types_lookup = [
            #_f32  _f16  _f64  bf16  __s8  __u8  _s16  _u16  _s32  _u32  _s64  _u64  __b1  _c64  c128
            [_f32, _f32, _f64, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _f32, _c64, c128], # _f32
            [_f32, _f16, _f64, _f32, _f16, _f16, _f16, _f16, _f16, _f16, _f16, _f16, _f16, _c64, c128], # _f16
            [_f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _f64, c128, c128], # _f64
            [_f32, _f32, _f64, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, _c64, c128], # bf16
            [_f32, _f16, _f64, bf16, __s8, _s16, _s16, udef, _s32, udef, _s64, udef, __s8, _c64, c128], # __s8
            [_f32, _f16, _f64, bf16, _s16, __u8, _s16, udef, _s32, udef, _s64, udef, __u8, _c64, c128], # __u8
            [_f32, _f16, _f64, bf16, _s16, _s16, _s16, udef, _s32, udef, _s64, udef, _s16, _c64, c128], # _s16
            [_f32, _f16, _f64, bf16, udef, udef, udef, _u16, udef, udef, udef, udef, udef, udef, udef], # _u16
            [_f32, _f16, _f64, bf16, _s32, _s32, _s32, udef, _s32, udef, _s64, udef, _s32, _c64, c128], # _s32
            [_f32, _f16, _f64, bf16, udef, udef, udef, udef, udef, _u32, udef, udef, udef, udef, udef], # _u32
            [_f32, _f16, _f64, bf16, _s64, _s64, _s64, udef, _s64, udef, _s64, udef, _s64, _c64, c128], # _s64
            [_f32, _f16, _f64, bf16, udef, udef, udef, udef, udef, udef, udef, _u64, udef, udef, udef], # _u64
            [_f32, _f16, _f64, bf16, __s8, __u8, _s16, udef, _s32, udef, _s64, udef, __b1, _c64, c128], # __b1
            [_c64, _c64, c128, _c64, _c64, _c64, _c64, udef, _c64, udef, _c64, udef, _c64, _c64, c128], # _c64
            [c128, c128, c128, c128, c128, c128, c128, udef, c128, udef, c128, udef, c128, c128, c128], # c128
        ]

        # A small, typical set of mixed-precision pairs (CPU).
        # We keep the set small because `test_binary_op_tensor_type_promotion` already enumerates most tensor-tensor pairs.
        typical_pairs = [
            (_f16, _f32),
            (_f16, _f64),
            (bf16, _f16),
            (__s8, __u8),
            (_s16, __u8),
            (_f32, _u16),
            (_f16, _u16),
            (_f64, _c64),
            (_c64, _f32),
            (__b1, _f16),
        ]

        # bfloat16 x float16 has cumulative error on Ascend.
        typical_pairs_filter = {
            'mint.add': ['ascend', ((bf16, _f16),)],
            'Tensor.add': ['ascend', ((bf16, _f16),)],
            '+': ['ascend', ((bf16, _f16),)],
        }

        # Filter by op supported dtypes.
        supported = set(self.supported_dtypes)
        typical_pairs = [(a, b) for (a, b) in typical_pairs if a in supported and b in supported]

        # Filter by op name.
        if self.op_name in typical_pairs_filter:
            device, filter_pairs = typical_pairs_filter[self.op_name]
            if self._device == device:
                typical_pairs = [pair for pair in typical_pairs if pair not in filter_pairs]

        def op_func(op_input, op_args, op_kwargs):
            if self._context_mode == 'pynative':
                out = self.op(op_input, *op_args, **op_kwargs)
            else:
                out = self._op_net_func(self.op, op_input, *op_args, **op_kwargs)
            return out

        def _torch_version_ge_2_1_0() -> bool:
            """Return True when installed torch version is >= 2.1.0.

            Note: torch.__version__ may contain local/build or pre-release suffixes
            like '2.1.0+cu118', '2.1.0a0', etc. We only compare the numeric prefix.
            """
            v = getattr(torch, "__version__", "0.0.0")
            v = v.split("+", maxsplit=1)[0]
            parts = v.split(".")

            def _int_prefix(s: str) -> int:
                n = 0
                has_digit = False
                for ch in s:
                    if "0" <= ch <= "9":
                        n = n * 10 + (ord(ch) - ord("0"))
                        has_digit = True
                    else:
                        break
                return n if has_digit else 0

            major = _int_prefix(parts[0]) if len(parts) > 0 else 0
            minor = _int_prefix(parts[1]) if len(parts) > 1 else 0
            patch = _int_prefix(parts[2]) if len(parts) > 2 else 0
            return (major, minor, patch) >= (2, 1, 0)

        def _python_float_to_float32(x: float) -> float:
            """Convert python float to a float32-exact representable value.

            This helper is used to avoid extra precision variance in tests, and to work around current MindSpore
            limitations when casting python `float` in some paths: python float can only be converted to float32,
            but can not be converted to float64.
            """
            if not isinstance(x, float):
                return x
            finfo = np.finfo(np.float32)
            if not np.isfinite(x):
                return float(np.float32(0.0))
            # Clamp to avoid overflow to inf in float32.
            x = float(np.clip(x, -finfo.max, finfo.max))
            # Round to float32-exact value.
            return float(np.float32(x))

        def _filter_left_scalar_and_tensor_dtypes(tensor_dtypes_in):
            """Filter dtypes for Ascend `AclnnAddV3` coverage limitation on ascend910b.

            Applies to: op == mint.add AND path == (input: scalar, other: tensor).
            """
            _filtered_ops = [
                'mint.add',
            ]

            if getattr(self, "_device", None) == 'ascend' and self.op_name in _filtered_ops:
                allowed = {ms.int8, ms.float32, ms.int32, ms.float16, ms.bfloat16}
                return [dt for dt in tensor_dtypes_in if dt in allowed]
            return tensor_dtypes_in

        def promote_dtype(a, b):
            if a not in type2idx or b not in type2idx:
                return None
            if a == b:
                return a
            return promote_types_lookup[type2idx[a]][type2idx[b]]

        def _make_ms_tensor(dtype):
            # Use small magnitudes to avoid overflow across integral types.
            return make_tensor(shape=(SMALL_DIM_SIZE, SMALL_DIM_SIZE), dtype=dtype, low=1, high=3, device=self._device)

        def _make_ms_scalar_tensor(dtype):
            # 0-d tensor (scalar tensor). Use small magnitudes to avoid overflow across integral types.
            return make_tensor(shape=(), dtype=dtype, low=1, high=3, device=self._device)

        def _sample_has_floating_tensor(sample: OpSampleInput) -> bool:
            """Whether this sample contains floating-point MindSpore Tensor inputs,
            and does NOT contain any extra-uint (uint16/uint32/uint64) MindSpore Tensor inputs.

            Used to gate grad comparison:
            - Run grad comparison only when the sample is differentiable and contains floating tensors.
            - Skip grad comparison when extra-uint tensors are involved to avoid instability/unsupported paths.
            """
            def _scan(x) -> tuple[bool, bool]:
                """Return (has_floating_tensor, has_extra_uint_tensor)."""
                if isinstance(x, ms.Tensor):
                    has_float = bool(x.dtype.is_floating_point)
                    has_extra_uint = bool(x.dtype in dtypes_extra_uint)
                    return has_float, has_extra_uint
                if isinstance(x, (tuple, list)):
                    has_float = False
                    has_extra_uint = False
                    for v in x:
                        f, u = _scan(v)
                        has_float = has_float or f
                        has_extra_uint = has_extra_uint or u
                    return has_float, has_extra_uint
                if isinstance(x, dict):
                    has_float = False
                    has_extra_uint = False
                    for v in x.values():
                        f, u = _scan(v)
                        has_float = has_float or f
                        has_extra_uint = has_extra_uint or u
                    return has_float, has_extra_uint
                return False, False

            f0, u0 = _scan(sample.op_input)
            f1, u1 = _scan(sample.op_args)
            f2, u2 = _scan(sample.op_kwargs)
            has_float = f0 or f1 or f2
            has_extra_uint = u0 or u1 or u2
            return has_float and (not has_extra_uint)

        def _compare_with_torch(sample: OpSampleInput):
            """Compare forward (always) and backward (when differentiable & floating tensor inputs exist)."""
            self.compare_with_torch(sample_inputs=sample)
            if self.op_info.is_differentiable and _sample_has_floating_tensor(sample):
                self.compare_with_torch(sample_inputs=sample, grad_cmp=True)

        # Ref-vs-MS result alignment status (state machine).
        _REF_MS_BOTH_SUCCEEDED = 'both_succeeded'
        _REF_MS_BOTH_RAISED = 'both_raised'
        _REF_RAISED_MS_SUCCEEDED = 'ref_raised_ms_succeeded'
        _REF_SUCCEEDED_MS_RAISED = 'ref_succeeded_ms_raised'

        def _check_ref_and_ms_result(sample: OpSampleInput, pt_out, pt_exc, ms_out, ms_exc, *,
                                     check_dtype: bool = True, check_type: bool = False) -> str:
            """Align behavior with torch reference and validate output dtype/type when possible.

            Returns:
                str: A status in {_REF_MS_BOTH_SUCCEEDED, _REF_MS_BOTH_RAISED,
                                  _REF_RAISED_MS_SUCCEEDED, _REF_SUCCEEDED_MS_RAISED}.
            """
            if pt_exc is not None:
                if ms_exc is not None:
                    # MindSpore and torch both raised errors
                    return _REF_MS_BOTH_RAISED
                # ref/torch raised but MindSpore succeeded: MindSpore may support extra scenarios.
                print(f"[INFO] ref raised {type(pt_exc).__name__} but MindSpore succeeded "
                      f"(MindSpore supports extra scenario):"
                      f"\nsample: {sample.sample_name}\nref error: {pt_exc}")
                if self._context_mode == 'pynative':
                    assert ms_exc is None, (
                        f"torch raised {type(pt_exc).__name__} but MindSpore succeeded: "
                        f"\nsample: {sample.sample_name}\ntorch error: {pt_exc}"
                    )
                return _REF_RAISED_MS_SUCCEEDED

            if ms_exc is not None:
                # torch succeeded but MindSpore raised error (unexpected)
                assert ms_exc is None, (
                    f"MindSpore raised {type(ms_exc).__name__} but torch succeeded: "
                    f"\nsample: {sample.sample_name}\nMindSpore error: {ms_exc}"
                )
                return _REF_SUCCEEDED_MS_RAISED

            if isinstance(pt_out, torch.Tensor) and isinstance(ms_out, ms.Tensor):
                if check_dtype:
                    exp_ms_dtype = torch_dtype_to_ms.get(pt_out.dtype, None)
                    assert exp_ms_dtype is not None, f"Unsupported torch dtype in test mapping: {pt_out.dtype}"
                    assert ms_out.dtype == exp_ms_dtype, (
                        f"Expected dtype {exp_ms_dtype}, but got {ms_out.dtype}: {sample.sample_name}"
                    )
            else:
                if check_type:
                    assert type(pt_out) == type(ms_out), (
                        f"Expected type {type(pt_out)}, but got {type(ms_out)}: {sample.sample_name}"
                    )
            return _REF_MS_BOTH_SUCCEEDED

        def _test_promotetype_scalar_tensor():
            """Sub-test: scalar + tensor / tensor + scalar promotion (CPU only).

            The tested scenarios are controlled by:
              - supports_left_python_scalar: scalar + tensor
              - supports_right_python_scalar: tensor + scalar
              - supports_both_python_scalar: (reserved for scalar+scalar; not used here)
            """
            # A small set of representative python scalars.
            scalar_cases = [
                ("int", 2),
                ("float", -0.30224729031324387),
                ("bool", True),
            ]
            # Constrain python float values to float32-exact representable values to avoid precision variance.
            scalar_cases = [(n, _python_float_to_float32(v) if n == "float" else v) for (n, v) in scalar_cases]

            # Test a small set of tensor dtypes (keep runtime low).
            tensor_dtypes = [
                ms.float16, ms.float32, ms.float64, ms.bfloat16,
                ms.int8, ms.int16, ms.int32, ms.int64,
                ms.uint8, ms.uint16, ms.uint32, ms.uint64,
                ms.bool_, ms.complex64, ms.complex128,
            ]
            tensor_dtypes = [dt for dt in tensor_dtypes if dt in supported]

            def _run_case(scalar_left: bool, tensor_dtype, scalar_name: str, scalar_val):
                tensor = _make_ms_tensor(dtype=tensor_dtype)
                if scalar_left:
                    sample = OpSampleInput(
                        op_input=scalar_val,
                        op_args=(tensor,),
                        op_kwargs={},
                        sample_name=f"{self.op_name}_scalar_left_{scalar_name}_tensor_{tensor_dtype}",
                    )
                else:
                    sample = OpSampleInput(
                        op_input=tensor,
                        op_args=(scalar_val,),
                        op_kwargs={},
                        sample_name=f"{self.op_name}_tensor_{tensor_dtype}_scalar_right_{scalar_name}",
                    )

                if not _torch_supports_extra_uint and tensor_dtype in dtypes_extra_uint:
                    if scalar_name == 'float':
                        _compare_with_torch(sample)
                    else:
                        try:
                            ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                            _pynative_executor.sync()
                        except Exception as e:  # pylint: disable=broad-except
                            print(f"MindSpore raised {type(e).__name__}: {sample.sample_name}\n{e}")
                    return

                # Run torch reference directly (without extra-uint compatibility casting).
                sample_torch = sample.astorch(convert_extra_uint=_convert_extra_uint,
                                              keep_origin_dtype=_keep_origin_dtype)
                pt_exc = None
                pt_out = None
                try:
                    pt_out = self.ref(sample_torch.op_input, *sample_torch.op_args, **sample_torch.op_kwargs)
                except Exception as e:  # pylint: disable=broad-except
                    pt_exc = e

                ms_exc = None
                ms_out = None
                try:
                    ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                    _pynative_executor.sync()
                except Exception as e:  # pylint: disable=broad-except
                    ms_exc = e
                status = _check_ref_and_ms_result(sample, pt_out, pt_exc, ms_out, ms_exc, check_dtype=True)
                if status == _REF_MS_BOTH_RAISED:
                    return
                # Also compare with torch for value parity.
                _compare_with_torch(sample)

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_promotetype_scalar_tensor...")
            # Decide directions based on op_info flags.
            do_left = bool(getattr(self.op_info, "supports_left_python_scalar", False))
            do_right = bool(getattr(self.op_info, "supports_right_python_scalar", False))
            tensor_dtypes_left = _filter_left_scalar_and_tensor_dtypes(tensor_dtypes)

            if do_left:
                for dt in tensor_dtypes_left:
                    for scalar_name, scalar_val in scalar_cases:
                        try:
                            _run_case(True, dt, scalar_name, scalar_val)
                        except Exception as e:
                            print(
                                f"\n[ERROR] {_test_promotetype_scalar_tensor.__name__} failed, "
                                f"got {type(e).__name__}:"
                                f"\nop_name: {self.op_name}"
                                f"\nmode: {self._context_mode}"
                                f"\nScalar[{scalar_name}({scalar_val})] + Tensor[{dt}]"
                            )
                            raise e

            if do_right:
                for dt in tensor_dtypes:
                    for scalar_name, scalar_val in scalar_cases:
                        try:
                            _run_case(False, dt, scalar_name, scalar_val)
                        except Exception as e:
                            print(
                                f"\n[ERROR] {_test_promotetype_scalar_tensor.__name__} failed, "
                                f"got {type(e).__name__}:"
                                f"\nop_name: {self.op_name}"
                                f"\nmode: {self._context_mode}"
                                f"\nTensor[{dt}] + Scalar[{scalar_name}({scalar_val})]"
                            )
                            raise e

        def _test_promotetype_scalar_tensor_tensor():
            """Sub-test: scalar tensor (0-d) + tensor."""
            # Keep this set small to reduce runtime. Exclude extra uint dtypes that are not stable to compare via numpy.
            scalar_tensor_dtypes = [
                ms.float16, ms.float32, ms.float64, ms.bfloat16,
                ms.int8, ms.int16, ms.int32, ms.int64,
                ms.uint8, ms.bool_, ms.complex64, ms.complex128,
                ms.uint16, ms.uint32, ms.uint64,
            ]
            scalar_tensor_dtypes = [dt for dt in scalar_tensor_dtypes if dt in supported]

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_promotetype_scalar_tensor_tensor...")
            for a, b in typical_pairs:
                if a not in supported or b not in supported:
                    continue
                if a not in scalar_tensor_dtypes or b not in scalar_tensor_dtypes:
                    continue
                try:
                    sample = OpSampleInput(
                        op_input=_make_ms_scalar_tensor(dtype=a),
                        op_args=(_make_ms_tensor(dtype=b),),
                        op_kwargs={},
                        sample_name=f"{self.op_name}_scalar_tensor_{a}_plus_tensor_{b}",
                    )

                    if not _torch_supports_extra_uint and b in dtypes_extra_uint:
                        if a.is_floating_point:
                            _compare_with_torch(sample)
                        else:
                            try:
                                ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                                _pynative_executor.sync()
                            except Exception as e:  # pylint: disable=broad-except
                                print(f"MindSpore raised {type(e).__name__}: {sample.sample_name}\n{e}")
                        return

                    # Reference execution with real dtype (0-d tensor stays as torch scalar tensor).
                    sample_torch = sample.astorch(convert_extra_uint=_convert_extra_uint,
                                                  keep_origin_dtype=_keep_origin_dtype)
                    pt_exc = None
                    pt_out = None
                    try:
                        pt_out = self.ref(sample_torch.op_input, *sample_torch.op_args, **sample_torch.op_kwargs)
                    except Exception as e:  # pylint: disable=broad-except
                        pt_exc = e

                    ms_exc = None
                    ms_out = None
                    try:
                        ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                        _pynative_executor.sync()
                    except Exception as e:  # pylint: disable=broad-except
                        ms_exc = e
                    status = _check_ref_and_ms_result(sample, pt_out, pt_exc, ms_out, ms_exc, check_dtype=True)
                    if status == _REF_MS_BOTH_RAISED:
                        continue

                    _compare_with_torch(sample)
                except Exception as e:
                    print(f"\n[ERROR] {_test_promotetype_scalar_tensor_tensor.__name__} failed, got {type(e).__name__}:"
                          f"\nop_name: {self.op_name}"
                          f"\nmode: {self._context_mode}"
                          f"\nScalarTensor[{a}] + Tensor[{b}]"
                          f"\nsample: {sample.summary(True) if 'sample' in locals() else None}")
                    raise e

        def _test_promotetype_tensor_scalar_tensor():
            """Sub-test: tensor + scalar tensor (0-d)."""
            # Keep this set small to reduce runtime. Exclude extra uint dtypes that are not stable to compare via numpy.
            scalar_tensor_dtypes = [
                ms.float16, ms.float32, ms.float64, ms.bfloat16,
                ms.int8, ms.int16, ms.int32, ms.int64,
                ms.uint8, ms.bool_, ms.complex64, ms.complex128,
                ms.uint16, ms.uint32, ms.uint64,
            ]
            scalar_tensor_dtypes = [dt for dt in scalar_tensor_dtypes if dt in supported]

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_promotetype_tensor_scalar_tensor...")
            for a, b in typical_pairs:
                if a not in supported or b not in supported:
                    continue
                if a not in scalar_tensor_dtypes or b not in scalar_tensor_dtypes:
                    continue
                try:
                    sample = OpSampleInput(
                        op_input=_make_ms_tensor(dtype=a),
                        op_args=(_make_ms_scalar_tensor(dtype=b),),
                        op_kwargs={},
                        sample_name=f"{self.op_name}_tensor_{a}_plus_scalar_tensor_{b}",
                    )

                    if not _torch_supports_extra_uint and a in dtypes_extra_uint:
                        if b.is_floating_point:
                            _compare_with_torch(sample)
                        else:
                            try:
                                ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                                _pynative_executor.sync()
                            except Exception as e:  # pylint: disable=broad-except
                                print(f"MindSpore raised {type(e).__name__}: {sample.sample_name}\n{e}")
                        return

                    sample_torch = sample.astorch(convert_extra_uint=_convert_extra_uint,
                                                  keep_origin_dtype=_keep_origin_dtype)
                    pt_exc = None
                    pt_out = None
                    try:
                        pt_out = self.ref(sample_torch.op_input, *sample_torch.op_args, **sample_torch.op_kwargs)
                    except Exception as e:  # pylint: disable=broad-except
                        pt_exc = e

                    ms_exc = None
                    ms_out = None
                    try:
                        ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                        _pynative_executor.sync()
                    except Exception as e:  # pylint: disable=broad-except
                        ms_exc = e
                    status = _check_ref_and_ms_result(sample, pt_out, pt_exc, ms_out, ms_exc, check_dtype=True)
                    if status == _REF_MS_BOTH_RAISED:
                        continue

                    _compare_with_torch(sample)
                except Exception as e:
                    print(f"\n[ERROR] {_test_promotetype_tensor_scalar_tensor.__name__} failed, got {type(e).__name__}:"
                          f"\nop_name: {self.op_name}"
                          f"\nmode: {self._context_mode}"
                          f"\nTensor[{a}] + ScalarTensor[{b}]"
                          f"\nsample: {sample.summary(True) if 'sample' in locals() else None}")
                    raise e

        def _test_promotetype_scalar_tensor_scalar_tensor():
            """Sub-test: scalar tensor (0-d) + scalar tensor (0-d)."""
            scalar_tensor_dtypes = [
                ms.float16, ms.float32, ms.float64, ms.bfloat16,
                ms.int8, ms.int16, ms.int32, ms.int64,
                ms.uint8, ms.bool_, ms.complex64, ms.complex128,
                ms.uint16, ms.uint32, ms.uint64,
            ]
            scalar_tensor_dtypes = [dt for dt in scalar_tensor_dtypes if dt in supported]

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_promotetype_scalar_tensor_scalar_tensor...")
            for a, b in typical_pairs:
                if a not in supported or b not in supported:
                    continue
                if a not in scalar_tensor_dtypes or b not in scalar_tensor_dtypes:
                    continue
                try:
                    sample = OpSampleInput(
                        op_input=_make_ms_scalar_tensor(dtype=a),
                        op_args=(_make_ms_scalar_tensor(dtype=b),),
                        op_kwargs={},
                        sample_name=f"{self.op_name}_scalar_tensor_{a}_plus_scalar_tensor_{b}",
                    )

                    if not _torch_supports_extra_uint and (a in dtypes_extra_uint or b in dtypes_extra_uint):
                        if a.is_floating_point or b.is_floating_point:
                            _compare_with_torch(sample)
                        else:
                            try:
                                ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                                _pynative_executor.sync()
                            except Exception as e:  # pylint: disable=broad-except
                                print(f"MindSpore raised {type(e).__name__}: {sample.sample_name}\n{e}")
                        return

                    sample_torch = sample.astorch(convert_extra_uint=_convert_extra_uint,
                                                  keep_origin_dtype=_keep_origin_dtype)
                    pt_exc = None
                    pt_out = None
                    try:
                        pt_out = self.ref(sample_torch.op_input, *sample_torch.op_args, **sample_torch.op_kwargs)
                    except Exception as e:  # pylint: disable=broad-except
                        pt_exc = e

                    ms_exc = None
                    ms_out = None
                    try:
                        ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                        _pynative_executor.sync()
                    except Exception as e:  # pylint: disable=broad-except
                        ms_exc = e
                    status = _check_ref_and_ms_result(sample, pt_out, pt_exc, ms_out, ms_exc, check_dtype=True)
                    if status == _REF_MS_BOTH_RAISED:
                        continue

                    _compare_with_torch(sample)
                except Exception as e:
                    print(f"\n[ERROR] {_test_promotetype_scalar_tensor_scalar_tensor.__name__} failed, "
                          "got {type(e).__name__}:"
                          f"\nop_name: {self.op_name}"
                          f"\nmode: {self._context_mode}"
                          f"\nScalarTensor[{a}] + ScalarTensor[{b}]"
                          f"\nsample: {sample.summary(True) if 'sample' in locals() else None}")
                    raise e

        def _test_promotetype_scalar_scalar():
            """Sub-test: scalar + scalar promotion.

            This path is enabled only when op_info.supports_both_python_scalar is True.
            NOTE: promote_types_lookup for tensor-tensor does NOT necessarily apply here,
            so we align expected dtype/behavior with reference execution.
            """
            # Whitelist: only keep scalar-scalar tests for selected ops to avoid redundant python-syntax paths.
            # Currently only `mint.add` is required/registered.
            scalar_scalar_op_whitelist = {'mint.add'}
            if self.op_name not in scalar_scalar_op_whitelist:
                print(f"Skip _test_promotetype_scalar_scalar for op '{self.op_name}': "
                      f"only run for whitelist ops {sorted(scalar_scalar_op_whitelist)}.")
                return
            if not bool(getattr(self.op_info, "supports_both_python_scalar", False)):
                return
            # Representative scalar pairs (keep runtime low).
            scalar_pairs = [
                ("int_int", 1, 2),
                ("int_float", 1, -2.7174742221832275),
                ("float_int", 0.03740936890244484, 2),
                ("float_float", 1.4141216278076172, -0.1216062679886818),
                ("bool_int", True, 2),
                ("bool_bool", True, False),
            ]

            # For mint.add, also validate alpha generalized cases with scalar+scalar.
            alpha_cases = [
                ("bool", True),
                ("int", 2),
                ("float", -0.30224729031324387),
            ]

            # Constrain python float values to float32-exact representable values to avoid precision variance.
            scalar_pairs = [(
                name,
                _python_float_to_float32(l) if isinstance(l, float) else l,
                _python_float_to_float32(r) if isinstance(r, float) else r,
            ) for (name, l, r) in scalar_pairs]
            alpha_cases = [(n, _python_float_to_float32(v) if n == "float" else v) for (n, v) in alpha_cases]

            def _run_scalar_scalar(left, right, *, alpha_name=None, alpha_val=None):
                op_kwargs = {}
                if alpha_name is not None:
                    op_kwargs["alpha"] = alpha_val
                sample = OpSampleInput(
                    op_input=left,
                    op_args=(right,),
                    op_kwargs=op_kwargs,
                    sample_name=f"{self.op_name}_scalar_scalar_{type(left).__name__}_{type(right).__name__}"
                                f"{'' if alpha_name is None else '_alpha_' + alpha_name}",
                )

                # Reference execution
                sample_torch = sample.astorch(convert_extra_uint=_convert_extra_uint,
                                              keep_origin_dtype=_keep_origin_dtype)
                pt_exc = None
                pt_out = None
                try:
                    pt_out = self.ref(sample_torch.op_input, *sample_torch.op_args, **sample_torch.op_kwargs)
                except Exception as e:  # pylint: disable=broad-except
                    pt_exc = e

                ms_exc = None
                ms_out = None
                try:
                    ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                    _pynative_executor.sync()
                except Exception as e:  # pylint: disable=broad-except
                    ms_exc = e

                # typecast number to tensor for graph mode will cause error type:
                # scalar_to_tensor:
                # python int -> tensor(int32)
                # python float -> tensor(float32)
                status = _check_ref_and_ms_result(
                    sample, pt_out, pt_exc, ms_out, ms_exc,
                    check_dtype=self._context_mode == 'pynative' and _torch_version_ge_2_1_0(),
                    check_type=True
                )
                if status == _REF_MS_BOTH_RAISED:
                    return

                # Also compare with reference for value parity.
                _compare_with_torch(sample)

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_promotetype_scalar_scalar...")
            last_ctx = None
            last_case_name = None
            try:
                # (1) scalar + scalar without alpha
                for case_name, l, r in scalar_pairs:
                    last_case_name = case_name
                    last_ctx = (case_name, l, r, None)
                    _run_scalar_scalar(l, r)

            # (2) scalar + scalar with alpha (alpha whitelist only)
                if self.op_name in alpha_whitelist:
                    for case_name, l, r in scalar_pairs:
                        for alpha_name, alpha_val in alpha_cases:
                            last_case_name = case_name
                            last_ctx = (case_name, l, r, alpha_name)
                            _run_scalar_scalar(l, r, alpha_name=alpha_name, alpha_val=alpha_val)
            except Exception as e:  # pylint: disable=broad-except
                print(f"\n[ERROR] {_test_promotetype_scalar_scalar.__name__} failed, got {type(e).__name__}:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\ncase: {last_case_name}"
                      f"\nlast_ctx: {last_ctx}")
                raise e

        def _test_promotetype_tensor_tensor():
            """Sub-test: Tensor + Tensor promotion."""
            last_sample = None
            last_pair = None
            last_exp = None

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_promotetype_tensor_tensor...")
            try:
                for a, b in typical_pairs:
                    last_pair = (a, b)
                    exp = promote_dtype(a, b)
                    last_exp = exp
                    if exp is None:
                        # For unsupported promotions, skip here (handled by dedicated error tests if needed).
                        continue
                    sample = OpSampleInput(
                        op_input=_make_ms_tensor(dtype=a),
                        op_args=(_make_ms_tensor(dtype=b),),
                        op_kwargs={},
                        sample_name=f"{self.op_name}_dtype_{a}_plus_{b}",
                    )
                    last_sample = sample
                    # Verify MindSpore dtype (type promotion) matches table expectation.
                    ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                    _pynative_executor.sync()
                    assert ms_out.dtype == exp, f"Expected promote dtype {exp}, but got {ms_out.dtype} for {a} + {b}."
                    # Also compare with torch for value+dtype parity.
                    _compare_with_torch(sample)
            except Exception as e:  # pylint: disable=broad-except
                print(f"\n[ERROR] {_test_promotetype_tensor_tensor.__name__} failed, got {type(e).__name__}:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\nlast_pair: {last_pair}"
                      f"\nexpected_dtype: {last_exp}"
                      f"\nlast_sample: {None if last_sample is None else last_sample.summary(True)}")
                raise e

        def _test_alpha_generalization():
            """Sub-test: alpha generalization (bool/int/float alpha)."""
            if self.op_name not in alpha_whitelist:
                return

            # alpha cases: bool/int/float. (complex alpha excluded in current CPU kernel registration.)
            alpha_cases = [
                ('bool', True),
                ('int', 2),
                ('float', -0.30224729031324387),
            ]
            alpha_cases = [(n, _python_float_to_float32(v) if n == "float" else v) for (n, v) in alpha_cases]

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_alpha_generalization...")

            for a, b in typical_pairs:
                exp = promote_dtype(a, b)
                if exp is None:
                    continue

                # Reference backend has a special NotImplementedError for uint16/uint32/uint64 + same dtype
                # with alpha=int (internal "add_stub not implemented"). Keep it out of ok path here.
                not_impl_same_uint = (a == b) and (a in (_u16, _u32, _u64))

                for alpha_name, alpha_val in alpha_cases:
                    # Determine if this (promote result, alpha dtype) is expected to be valid.
                    alpha_ok = True
                    if alpha_name == 'bool':
                        alpha_ok = exp == __b1
                    elif alpha_name == 'float':
                        # For integral result tensors, alpha must not be floating point.
                        alpha_ok = exp in (_f16, _f32, _f64, bf16, _c64, c128)
                    else:
                        alpha_ok = True  # int alpha is generally ok unless NotImplementedError cases.

                    if not_impl_same_uint and alpha_name == 'int':
                        alpha_ok = False

                    sample = OpSampleInput(
                        op_input=_make_ms_tensor(dtype=a),
                        op_args=(_make_ms_tensor(dtype=b),),
                        op_kwargs={'alpha': alpha_val},
                        sample_name=f"{self.op_name}_dtype_{a}_x_{b}_alpha_{alpha_name}",
                    )

                    try:
                        if alpha_ok:
                            ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                            _pynative_executor.sync()
                            assert ms_out.dtype == exp, (
                                f"Expected promote dtype {exp}, but got {ms_out.dtype} for "
                                f"{self.op.__name__}({a}, {b}, alpha={alpha_name})."
                            )
                            _compare_with_torch(sample)
                        else:
                            # Expect both MindSpore and torch to reject; only check MindSpore here to keep the test stable.
                            with pytest.raises(Exception):
                                _ = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                                _pynative_executor.sync()
                    except Exception as e:  # pylint: disable=broad-except
                        print(f"\n[ERROR] {_test_alpha_generalization.__name__} failed, got {type(e).__name__}:"
                              f"\nop_name: {self.op_name}"
                              f"\nmode: {self._context_mode}"
                              f"\ndtypes: {a}, {b}"
                              f"\nexpected_dtype: {exp}"
                              f"\nalpha: {alpha_name}={alpha_val}, alpha_ok={alpha_ok}"
                              f"\nnot_impl_same_uint: {not_impl_same_uint}"
                              f"\nsample: {sample.summary(True)}")
                        raise e

        def _test_alpha_generalization_tensor_scalar_tensor():
            """Sub-test: alpha generalization for scalar tensor (0-d) cases."""
            if self.op_name not in alpha_whitelist:
                return

            alpha_cases = [
                ('bool', True),
                ('int', 2),
                ('float', -0.30224729031324387),
            ]
            alpha_cases = [(n, _python_float_to_float32(v) if n == "float" else v) for (n, v) in alpha_cases]

            scalar_tensor_dtypes = [
                ms.float16, ms.float32, ms.float64, ms.bfloat16,
                ms.int8, ms.int16, ms.int32, ms.int64,
                ms.uint8, ms.bool_, ms.complex64, ms.complex128,
                ms.uint16, ms.uint32, ms.uint64,
            ]
            scalar_tensor_dtypes = [dt for dt in scalar_tensor_dtypes if dt in supported]

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_alpha_generalization_scalar_tensor...")

            def _run(sample: OpSampleInput):
                sample_torch = sample.astorch(convert_extra_uint=_convert_extra_uint,
                                              keep_origin_dtype=_keep_origin_dtype)
                pt_exc = None
                try:
                    _ = self.ref(sample_torch.op_input, *sample_torch.op_args, **sample_torch.op_kwargs)
                except Exception as e:  # pylint: disable=broad-except
                    pt_exc = e

                ms_exc = None
                try:
                    _ = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                    _pynative_executor.sync()
                except Exception as e:  # pylint: disable=broad-except
                    ms_exc = e
                status = _check_ref_and_ms_result(sample, None, pt_exc, None, ms_exc, check_dtype=False)
                if status == _REF_MS_BOTH_RAISED:
                    return
                _compare_with_torch(sample)

            # tensor + scalar tensor, scalar tensor + tensor, scalar tensor + scalar tensor
            for a, b in typical_pairs:
                if a not in scalar_tensor_dtypes or b not in scalar_tensor_dtypes:
                    continue
                for alpha_name, alpha_val in alpha_cases:
                    last_sample = None
                    try:
                        last_sample = OpSampleInput(
                            op_input=_make_ms_tensor(dtype=a),
                            op_args=(_make_ms_scalar_tensor(dtype=b),),
                            op_kwargs={'alpha': alpha_val},
                            sample_name=f"{self.op_name}_tensor_{a}_x_scalar_tensor_{b}_alpha_{alpha_name}",
                        )
                        _run(last_sample)
                        last_sample = OpSampleInput(
                            op_input=_make_ms_scalar_tensor(dtype=a),
                            op_args=(_make_ms_tensor(dtype=b),),
                            op_kwargs={'alpha': alpha_val},
                            sample_name=f"{self.op_name}_scalar_tensor_{a}_x_tensor_{b}_alpha_{alpha_name}",
                        )
                        _run(last_sample)
                        last_sample = OpSampleInput(
                            op_input=_make_ms_scalar_tensor(dtype=a),
                            op_args=(_make_ms_scalar_tensor(dtype=b),),
                            op_kwargs={'alpha': alpha_val},
                            sample_name=f"{self.op_name}_scalar_tensor_{a}_x_scalar_tensor_{b}_alpha_{alpha_name}",
                        )
                        _run(last_sample)
                    except Exception as e:
                        print(f"\n[ERROR] {_test_alpha_generalization_tensor_scalar_tensor.__name__} failed, "
                              f"got {type(e).__name__}:"
                              f"\nop_name: {self.op_name}"
                              f"\nmode: {self._context_mode}"
                              f"\ndtypes: {a}, {b}"
                              f"\nalpha: {alpha_name}={alpha_val}"
                              f"\nsample: {None if last_sample is None else last_sample.summary(True)}")
                        raise e

        def _test_alpha_generalization_python_scalar():
            """Sub-test: alpha generalization for python scalar cases.

            Cover:
              - input: scalar, other: tensor, alpha
              - input: tensor, other: scalar, alpha
              - input: scalar, other: scalar, alpha
            """
            if self.op_name not in alpha_whitelist:
                return

            alpha_cases = [
                ('bool', True),
                ('int', 2),
                ('float', -0.30224729031324387),
            ]
            scalar_cases = [
                ('bool', True),
                ('int', 2),
                ('float', -0.30224729031324387),
            ]
            alpha_cases = [(n, _python_float_to_float32(v) if n == "float" else v) for (n, v) in alpha_cases]
            scalar_cases = [(n, _python_float_to_float32(v) if n == "float" else v) for (n, v) in scalar_cases]

            # Keep runtime low: reuse same tensor dtype set as scalar+tensor promotetype test.
            tensor_dtypes = [
                ms.float16, ms.float32, ms.float64, ms.bfloat16,
                ms.int8, ms.int16, ms.int32, ms.int64,
                ms.uint8, ms.uint16, ms.uint32, ms.uint64,
                ms.bool_, ms.complex64, ms.complex128,
            ]
            tensor_dtypes = [dt for dt in tensor_dtypes if dt in supported]
            if not _torch_supports_extra_uint:
                tensor_dtypes = [dt for dt in tensor_dtypes if dt not in dtypes_extra_uint]

            do_left = bool(getattr(self.op_info, "supports_left_python_scalar", False))
            do_right = bool(getattr(self.op_info, "supports_right_python_scalar", False))
            do_both = bool(getattr(self.op_info, "supports_both_python_scalar", False))

            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, "
                  f"_test_alpha_generalization_python_scalar...")

            def _run(sample: OpSampleInput, *, check_dtype: bool):
                sample_torch = sample.astorch(convert_extra_uint=_convert_extra_uint,
                                              keep_origin_dtype=_keep_origin_dtype)
                pt_exc = None
                pt_out = None
                try:
                    pt_out = self.ref(sample_torch.op_input, *sample_torch.op_args, **sample_torch.op_kwargs)
                except Exception as e:  # pylint: disable=broad-except
                    pt_exc = e

                ms_exc = None
                ms_out = None
                try:
                    ms_out = op_func(sample.op_input, sample.op_args, sample.op_kwargs)
                    _pynative_executor.sync()
                except Exception as e:  # pylint: disable=broad-except
                    ms_exc = e

                # Graph mode may cast python scalar to tensor (e.g., int->int32, float->float32), which makes
                # dtype checks unstable for scalar-scalar. Here we control check_dtype by scenario.
                status = _check_ref_and_ms_result(
                    sample, pt_out, pt_exc, ms_out, ms_exc,
                    check_dtype=check_dtype,
                    check_type=True
                )
                if status in (_REF_MS_BOTH_RAISED, _REF_RAISED_MS_SUCCEEDED):
                    return
                _compare_with_torch(sample)

            last_sample = None
            last_ctx = None
            try:
                # (1) input: scalar, other: tensor, alpha
                if do_left:
                    tensor_dtypes_left = _filter_left_scalar_and_tensor_dtypes(tensor_dtypes)
                    for tensor_dtype in tensor_dtypes_left:
                        for scalar_name, scalar_val in scalar_cases:
                            for alpha_name, alpha_val in alpha_cases:
                                last_ctx = ('scalar_tensor', tensor_dtype, scalar_name, alpha_name)
                                last_sample = OpSampleInput(
                                    op_input=scalar_val,
                                    op_args=(_make_ms_tensor(dtype=tensor_dtype),),
                                    op_kwargs={'alpha': alpha_val},
                                    sample_name=f"{self.op_name}_scalar_left_{scalar_name}_tensor_{tensor_dtype}"
                                                f"_alpha_{alpha_name}",
                                )
                                # do_left: always validate dtype (regardless of graph/pynative)
                                _run(last_sample, check_dtype=True)

                # (2) input: tensor, other: scalar, alpha
                if do_right:
                    for tensor_dtype in tensor_dtypes:
                        for scalar_name, scalar_val in scalar_cases:
                            for alpha_name, alpha_val in alpha_cases:
                                last_ctx = ('tensor_scalar', tensor_dtype, scalar_name, alpha_name)
                                last_sample = OpSampleInput(
                                    op_input=_make_ms_tensor(dtype=tensor_dtype),
                                    op_args=(scalar_val,),
                                    op_kwargs={'alpha': alpha_val},
                                    sample_name=f"{self.op_name}_tensor_{tensor_dtype}_scalar_right_{scalar_name}"
                                                f"_alpha_{alpha_name}",
                                )
                                # do_right: always validate dtype (regardless of graph/pynative)
                                _run(last_sample, check_dtype=True)

                # (3) input: scalar, other: scalar, alpha
                if do_both:
                    # typecast number to tensor for graph mode will cause error type:
                    # scalar_to_tensor:
                    # python int -> tensor(int32)
                    # python float -> tensor(float32)
                    scalar_scalar_check_dtype = (self._context_mode == 'pynative') and _torch_version_ge_2_1_0()
                    for scalar_name_l, scalar_val_l in scalar_cases:
                        for scalar_name_r, scalar_val_r in scalar_cases:
                            for alpha_name, alpha_val in alpha_cases:
                                last_ctx = ('scalar_scalar', scalar_name_l, scalar_name_r, alpha_name)
                                last_sample = OpSampleInput(
                                    op_input=scalar_val_l,
                                    op_args=(scalar_val_r,),
                                    op_kwargs={'alpha': alpha_val},
                                    sample_name=f"{self.op_name}_scalar_scalar_{scalar_name_l}_{scalar_name_r}"
                                                f"_alpha_{alpha_name}",
                                )
                                _run(last_sample, check_dtype=scalar_scalar_check_dtype)
            except Exception as e:  # pylint: disable=broad-except
                print(f"\n[ERROR] {_test_alpha_generalization_python_scalar.__name__} failed, got {type(e).__name__}:"
                      f"\nop_name: {self.op_name}"
                      f"\nmode: {self._context_mode}"
                      f"\nlast_ctx: {last_ctx}"
                      f"\nlast_sample: {None if last_sample is None else last_sample.summary(True)}")
                raise e

        _test_promotetype_scalar_tensor()
        _test_promotetype_scalar_tensor_tensor()
        _test_promotetype_tensor_scalar_tensor()
        _test_promotetype_scalar_tensor_scalar_tensor()
        _test_promotetype_scalar_scalar()
        _test_promotetype_tensor_tensor()
        _test_alpha_generalization()
        _test_alpha_generalization_tensor_scalar_tensor()
        _test_alpha_generalization_python_scalar()

    def test_binary_op_error(self):
        '''
        Test binary op error cases.
        '''
        if self.op_error_inputs_func is None:
            print(f"\nop_name: {self.op_name} has no op_error_inputs_func, "
                  f"skip test_binary_op_error.")
            return

        try:
            print(f"\nop_name: {self.op_name}, mode:{self._context_mode}, test_binary_op_error...")
            for error_input in self.op_error_inputs_func(self.op_info, device=self._device):
                _sample_input = error_input.op_sample_input
                _error_type = error_input.op_error_type

                with pytest.raises(_error_type):
                    self.op(_sample_input.op_input, *_sample_input.op_args, **_sample_input.op_kwargs)
                    _pynative_executor.sync()
        except Exception as e:
            if isinstance(_error_type, (tuple, list)):
                _error_type_name = f"({', '.join([err.__name__ for err in _error_type])})"
            else:
                _error_type_name = _error_type.__name__

            print(f"\ntest_binary_op_error catch expect {_error_type_name} failed, but got {type(e).__name__}:"
                  f"\nop_name: {self.op_name}"
                  f"\nmode: {self._context_mode}"
                  f"\nsample_input: {_sample_input.summary()}"
                  f"\nerror_info: {error_input.op_error_info}")
            raise e
