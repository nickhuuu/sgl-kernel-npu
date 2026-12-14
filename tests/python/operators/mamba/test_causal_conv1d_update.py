from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(32, 2048, 4, 1), (4, 4096, 4, 4)]


def generate_data(shape, dtype, has_bias, speculative):
    batch, dim, width, steps = shape
    torch.manual_seed(42)
    state_len = width - 1 + steps - 1
    x = torch.randn(batch, steps, dim, dtype=dtype).transpose(1, 2)
    if not speculative:
        x = x.squeeze(-1)
    state = torch.randn(batch + 1, state_len, dim, dtype=dtype).transpose(1, 2)
    weight = torch.randn(dim, width, dtype=dtype)
    bias = torch.randn(dim, dtype=dtype) if has_bias else None
    indices = torch.arange(batch, dtype=torch.int32).flip(0)
    accepted = torch.ones(batch, dtype=torch.int32) if speculative else None
    intermediate = (
        torch.full((batch + 1, steps, dim, width - 1), -99, dtype=dtype)
        if speculative
        else None
    )
    return dict(
        x=x,
        conv_state=state,
        weight=weight,
        bias=bias,
        activation="swish",
        conv_state_indices=indices,
        num_accepted_tokens=accepted,
        intermediate_conv_window=intermediate,
    )


def _assert_original_standard(actual, expected):
    delta = (actual.float() - expected.float()).abs()
    if delta.max() <= 1e-6:
        return
    ratio = delta.square().mean().sqrt() / (
        expected.float().square().mean().sqrt() + 1e-8
    )
    assert_accuracy(
        ratio,
        torch.zeros_like(ratio),
        standard={"torch.float32": AccuracyStandard(1e-3, 0)},
    )


@pytest.mark.parametrize(
    "shape,has_bias",
    [
        ((16, 1024, 3, 1), True),
        ((32, 1024, 3, 1), False),
        ((32, 2048, 3, 1), True),
        ((64, 2048, 3, 1), False),
        ((16, 1024, 4, 1), True),
        ((32, 1024, 4, 1), False),
        ((32, 2048, 4, 1), True),
        ((64, 2048, 4, 1), False),
    ],
)
def test_decode(shape, has_bias):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    kwargs = generate_data(shape, torch.float16, has_bias, False)
    _check(causal_conv1d_update, kwargs, shape, original_standard=True)


def _check(operator, kwargs, shape, original_standard):
    impl, impl_ref = get_test_impls()
    executor = make_executor(operator, kwargs=kwargs)
    if not get_skip_acc_check():
        require_distinct_impls(operator, impl, impl_ref)
        reference = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in kwargs.items()
        }
        expected = operator(**reference, impl=impl_ref)
        actual = executor()
        if kwargs["num_accepted_tokens"] is not None:
            assert actual.data_ptr() == kwargs["x"].data_ptr()
        if original_standard:
            _assert_original_standard(actual, expected)
        else:
            assert_accuracy(actual, expected)
        assert_accuracy(
            kwargs["conv_state"],
            reference["conv_state"],
            standard={str(kwargs["conv_state"].dtype): AccuracyStandard(0, 0)},
        )
        if kwargs["intermediate_conv_window"] is not None:
            assert_accuracy(
                kwargs["intermediate_conv_window"],
                reference["intermediate_conv_window"],
                standard={str(kwargs["conv_state"].dtype): AccuracyStandard(0, 0)},
            )
        executor.accuracy_checked = True
    # State and input restoration are included in this stateful end-to-end measurement.
    initial = generate_data(
        shape,
        kwargs["x"].dtype,
        kwargs["bias"] is not None,
        kwargs["num_accepted_tokens"] is not None,
    )

    def run():
        kwargs["x"].copy_(initial["x"])
        kwargs["conv_state"].copy_(initial["conv_state"])
        return executor()

    run.func = executor.func
    run.impl, run.impl_ref, run.accuracy_checked = (
        executor.impl,
        executor.impl_ref,
        executor.accuracy_checked,
    )
    check_performance(run, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "shape,dtype",
    [pytest.param((1, 1024, 4, 4), torch.float16, id="speculative-four-tokens")],
)
def test_speculative(shape, dtype):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    kwargs = generate_data(shape, dtype, True, True)
    _check(causal_conv1d_update, kwargs, shape, original_standard=False)


def _decode_inputs(batch, dim, width, dtype, gap, rank):
    # Integer-valued inputs make all products and sums exact in FP16/BF16.
    def values(*shape):
        return torch.randint(-2, 3, shape, dtype=torch.int32).to(dtype)

    x = values(batch, dim)
    if rank == 3:
        x = x.unsqueeze(-1)
    backing = values(batch + 2, width - 1 + gap, dim)
    weight = values(dim, width)
    return x, backing, weight


@pytest.mark.parametrize(
    "batch,dim,width,slots,pad,gap,rank,dtype",
    [
        (4, 9728, 4, [5, -1, 0, 2], -1, 1, 2, torch.bfloat16),
        (3, 257, 3, [2, 0, 4], 0, 2, 3, torch.float16),
        (2, 128, 2, [-1, -1], -1, 0, 2, torch.float16),
        (2, 128, 4, None, 0, 0, 3, torch.float16),
    ],
)
def test_explicit_triton_decode(
    batch, dim, width, slots, pad, gap, rank, dtype, monkeypatch
):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    module = import_module("sgl_kernel_npu.operators.mamba.causal_conv1d_update")

    def unexpected_decode(*args, **kwargs):
        pytest.fail("explicit Triton decode must not call the PyTorch helper")

    monkeypatch.setattr(module, "_decode_fn", unexpected_decode)
    x, backing, weight = _decode_inputs(batch, dim, width, dtype, gap, rank)
    original = x.clone()
    expected = x.clone()
    expected_state = backing.clone()
    indices = None if slots is None else torch.tensor(slots, dtype=torch.int32)
    # A native gather with -1 would select the last live slot, so compare
    # directly to the per-request convolution and the full physical pool.
    for row, slot in enumerate(range(batch) if slots is None else slots):
        if slots is not None and slot == pad:
            continue
        window = torch.cat((backing[slot, gap:], x[row].reshape(1, dim)))
        expected[row] = (window.T.float() * weight.float()).sum(-1).reshape_as(x[row])
        expected_state[slot, gap:] = window[1:]

    result = causal_conv1d_update(
        x,
        backing[:, gap:].transpose(1, 2),
        weight,
        conv_state_indices=indices,
        pad_slot_id=pad,
        impl="triton",
    )
    assert result.data_ptr() != x.data_ptr()
    torch.testing.assert_close(x, original, atol=0, rtol=0)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    torch.testing.assert_close(backing, expected_state, atol=0, rtol=0)


def test_explicit_triton_decode_strided_bias_and_fp16_products():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    # A raw contiguous read of this bias would pick up the sentinel values.
    dim = 128
    bias_storage = torch.full((dim, 2), -91.0, dtype=torch.float16)
    bias_storage[:, 0] = torch.arange(dim, dtype=torch.int32) % 7
    bias = bias_storage[:, 0]
    x = torch.full((dim, 2), 256.0, dtype=torch.float16)
    x[:, 1] = 255.0
    x = x.T
    original = x.clone()
    assert bias.stride(0) == 2 and x.stride(1) == 2

    # 256 * 256 overflows FP16 before the opposite tap cancels it.
    state = x.new_full((2, dim, 1), 256.0)
    weight = x.new_full((dim, 2), 256.0)
    weight[:, 1] = -256.0
    expected = (256.0 * (256.0 - x.float()) + bias.float()).to(x.dtype)
    result = causal_conv1d_update(x, state, weight, bias=bias, impl="triton")
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    torch.testing.assert_close(x, original, atol=0, rtol=0)
    torch.testing.assert_close(state[..., 0], original, atol=0, rtol=0)


def test_explicit_triton_decode_empty_batch():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    x, backing, weight = _decode_inputs(0, 128, 4, torch.float16, 0, 2)
    before = backing.clone()
    out = causal_conv1d_update(x, backing.transpose(1, 2), weight, impl="triton")
    assert out.shape == x.shape and out.dtype == x.dtype
    torch.testing.assert_close(backing, before, atol=0, rtol=0)


@pytest.mark.parametrize("width,tokens,history", [(5, 1, 4), (4, 2, 3), (4, 1, 2)])
def test_explicit_triton_decode_rejects_unsupported_window(width, tokens, history):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    x = torch.zeros(1, 128, tokens, dtype=torch.float16)
    state = x.new_zeros((1, history, 128)).transpose(1, 2)
    weight = x.new_ones((128, width))
    with pytest.raises(ValueError, match="Triton decode requires one token"):
        causal_conv1d_update(x, state, weight, impl="triton")
