# Copyright 2024 Huawei Technologies Co., Ltd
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
""" InferValue test for mint.add """
import pytest
import numpy as np
import mindspore as ms
from mindspore import Tensor, mint, nn
from mindspore.common.dtype import _dtype_to_nptype


class AddInferValueNet(nn.Cell):
    def __init__(self, x, y, alpha=1):
        super(AddInferValueNet, self).__init__()
        self.op = mint.add
        self.x = x
        self.y = y
        self.alpha = alpha

    def construct(self):
        return self.op(self.x, self.y, alpha=self.alpha)


def test_mint_add_infer_value():
    """
    Feature: InferValue test for mint.add
    Description: Test InferValue for mint.add
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE)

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

    alphas = (True, 2, -0.5)
    other_scalars = (True, 2, -0.5)

    bool_dts = {ms.bool_}
    int_dts = {
        ms.int8, ms.uint8, ms.int16, ms.uint16, ms.int32, ms.uint32, ms.int64, ms.uint64
    }
    float_dts = {ms.float16, ms.float32, ms.float64, ms.bfloat16}
    complex_dts = {ms.complex64, ms.complex128}

    def _get_rng_seed():
        ii32 = np.iinfo(np.int32)
        seed = np.random.randint(0, ii32.max, size=1).astype(np.int32)
        return seed

    def _dtype_level(dt):
        if dt in bool_dts:
            return 0
        if dt in int_dts:
            return 1
        if dt in float_dts:
            return 2
        if dt in complex_dts:
            return 3
        return 3

    def _promote_tensor_scalar_dtype(tensor_dt, scalar_dt):
        return scalar_dt if _dtype_level(tensor_dt) < _dtype_level(scalar_dt) else tensor_dt

    def _alpha_unsupported(alpha, promote_dt):
        if isinstance(alpha, bool) and promote_dt != ms.bool_:
            return True
        if isinstance(alpha, float) and (promote_dt in int_dts or promote_dt in bool_dts):
            return True
        return False

    def _generate_np_array(ms_dt, shape=(4, 4)):
        def _f32_to_bf16_f32_rne(x):
            x = np.asarray(x, dtype=np.float32)
            u = x.view(np.uint32)

            lsb = (u >> 16) & 1
            rounded = u + (0x7FFF + lsb)

            bf16_as_u = rounded & np.uint32(0xFFFF0000)
            return bf16_as_u.view(np.float32)

        if ms_dt in (ms.uint8, ms.uint16, ms.uint32, ms.uint64):
            return np.random.randint(0, 10, shape, dtype=np.int32)
        if ms_dt in (ms.int8, ms.int16, ms.int32, ms.int64):
            return np.random.randint(-10, 10, shape, dtype=np.int32)
        if ms_dt in (ms.float16, ms.float32, ms.float64):
            return np.random.randn(*shape).astype(np.float32)
        if ms_dt in (ms.complex64, ms.complex128):
            return np.random.randn(*shape).astype(np.float32) + 1j * np.random.randn(*shape).astype(np.float32)
        if ms_dt in (ms.bool_,):
            return np.random.randint(0, 2, shape, dtype=np.bool_)
        if ms_dt in (ms.bfloat16,):
            return _f32_to_bf16_f32_rne(np.random.randn(*shape).astype(np.float32))
        raise ValueError(f"Unsupported dtype: {ms_dt}")

    def _compare_with_expect(promote_dt, expect, output):
        if promote_dt in (ms.float16,):
            loss = 1e-3
        elif promote_dt in (ms.bfloat16,):
            loss = 4e-3
        elif promote_dt in (ms.float32, ms.complex64):
            loss = 1e-4
        elif promote_dt in (ms.float64, ms.complex128):
            loss = 1e-5
        else:
            loss = 0

        assert output.dtype == promote_dt
        if output.dtype == ms.bfloat16:
            output_np = output.asnumpy().astype(np.float32)
            expect_np = expect.astype(np.float32)
        else:
            output_np = output.asnumpy()
            expect_np = expect.astype(output_np.dtype) if expect.dtype != output_np.dtype else expect

        np.testing.assert_allclose(output_np,
                                   expect_np,
                                   rtol=loss,
                                   atol=loss,
                                   equal_nan=True)

    # tensor + tensor
    for x_dt in order:
        for y_dt in order:
            promote_dt = promote_types_lookup[type2idx[x_dt]][type2idx[y_dt]]
            for alpha in alphas:

                seed = _get_rng_seed()
                np.random.seed(seed)
                x_np = _generate_np_array(x_dt)
                y_np = _generate_np_array(y_dt)

                x = Tensor(x_np, dtype=x_dt)
                y = Tensor(y_np, dtype=y_dt)
                net = AddInferValueNet(x, y, alpha)

                if promote_dt is None or _alpha_unsupported(alpha, promote_dt):
                    with pytest.raises(TypeError):
                        out = net()
                        print(out)
                    continue

                try:
                    x_np = x_np.astype(_dtype_to_nptype(x_dt)) if x_dt != ms.bfloat16 else x_np
                    y_np = y_np.astype(_dtype_to_nptype(y_dt)) if y_dt != ms.bfloat16 else y_np
                    expect_np = x_np + y_np * alpha

                    out = net()
                    _compare_with_expect(promote_dt, expect_np, out)
                except Exception as e: # pylint: disable=broad-except
                    print(f"\ntensor + tensor test failed, x_dt: Tensor[{x_dt}], y_dt: Tensor[{y_dt}], alpha: {alpha}"
                          f"\nseed: {seed}"
                          f"\npromote_dt: {promote_dt}"
                          f"\nout: {out}, dtype: {out.dtype}"
                          f"\nexpect: {expect_np}, dtype: {expect_np.dtype}"
                          f"\nerror: {e.__class__.__name__}")
                    raise

    # tensor + scalar
    for x_dt in order:
        for other in other_scalars:
            other_dt = ms.bool_ if isinstance(other, bool) else (ms.int64 if isinstance(other, int) else ms.float32)
            promote_dt = _promote_tensor_scalar_dtype(x_dt, other_dt)
            for alpha in alphas:

                seed = _get_rng_seed()
                np.random.seed(seed)
                x_np = _generate_np_array(x_dt)

                x = Tensor(x_np, dtype=x_dt)
                net = AddInferValueNet(x, other, alpha)

                if _alpha_unsupported(alpha, promote_dt):
                    with pytest.raises(TypeError):
                        out = net()
                        print(out)
                    continue

                try:
                    x_np = x_np.astype(_dtype_to_nptype(x_dt)) if x_dt != ms.bfloat16 else x_np
                    expect_np = x_np + other * alpha

                    out = net()
                    _compare_with_expect(promote_dt, expect_np, out)
                except Exception as e: # pylint: disable=broad-except
                    print(f"\ntensor + scalar test failed, x_dt: Tensor[{x_dt}], other: "
                          f"{type(other).__name__}({other}), alpha: {alpha}"
                          f"\nseed: {seed}"
                          f"\npromote_dt: {promote_dt}"
                          f"\nout: {out}, dtype: {out.dtype}"
                          f"\nexpect: {expect_np}, dtype: {expect_np.dtype}"
                          f"\nerror: {e.__class__.__name__}")
                    raise

    # scalar + tensor
    for y_dt in order:
        for input_scalar in other_scalars:
            input_dt = ms.bool_ if isinstance(input_scalar, bool) else (
                ms.int64 if isinstance(input_scalar, int) else ms.float32
            )
            promote_dt = _promote_tensor_scalar_dtype(y_dt, input_dt)
            for alpha in alphas:

                seed = _get_rng_seed()
                np.random.seed(seed)
                y_np = _generate_np_array(y_dt)

                y = Tensor(y_np, dtype=y_dt)
                net = AddInferValueNet(input_scalar, y, alpha)

                if _alpha_unsupported(alpha, promote_dt):
                    with pytest.raises(TypeError):
                        out = net()
                        print(out)
                    continue

                try:
                    y_np = y_np.astype(_dtype_to_nptype(y_dt)) if y_dt != ms.bfloat16 else y_np
                    expect_np = input_scalar + y_np * alpha

                    out = net()
                    _compare_with_expect(promote_dt, expect_np, out)
                except Exception as e: # pylint: disable=broad-except
                    print(f"\nscalar + tensor test failed, input: {type(input_scalar).__name__}({input_scalar}), "
                          f"y_dt: Tensor[{y_dt}], alpha: {alpha}"
                          f"\nseed: {seed}"
                          f"\npromote_dt: {promote_dt}"
                          f"\nout: {out}, dtype: {out.dtype}"
                          f"\nexpect: {expect_np}, dtype: {expect_np.dtype}"
                          f"\nerror: {e.__class__.__name__}")
                    raise
