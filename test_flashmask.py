import os
import math
import itertools
import contextlib
from unittest import mock
import pytest
from einops import rearrange, repeat
import paddle
try:
    from flashmask.cute.interface import flashmask_attention
except (ImportError, ModuleNotFoundError):
    # Note(umiswing): comment it out if you really want to test in the old way
    assert False
    from paddle.nn.functional.flash_attention import flashmask_attention
try:
    import flashmask.cute.ops.fwd as fwd_ops
except (ImportError, ModuleNotFoundError):
    fwd_ops = None

from generate_startend_row_indices import (
  startend_row_indices_to_attn_bias,
  generate_none_mask,
  generate_sliding_window_mask,
  generate_causal_document_mask,
  generate_document_mask,
  generate_share_question_mask,
  generate_global_sliding_window_mask,
  generate_causal_blockwise_mask,
  generate_prefix_lm_document_mask,
  generate_prefix_lm_causal_mask,
  generate_qk_sparse_mask,
  generate_random_eviction_mask,
  generate_empty_mask,
)
from functools import partial
from test_util import attention_ref, detect_fa_versions, kv_shared_detected, KV_SHARED_D_DV

# batch_size, seqlen_q, seqlen_k, nheads, nheads_kv
shape_cases = (
    [
        (2840, 32, 32, 16, 4),
        (1, 300, 300, 16, 16),
        # (2, 8192, 32768, 32, 4), # this will oom
        # (2, 8192, 8192, 32, 4),  # this will oom
        (2, 8192, 8192, 14, 1),
        (2, 16384, 16384, 4, 1),
        (1, 1, 127, 1, 1),
        (2, 1, 2048, 16, 1),
        (2, 1, 4096, 32, 8),
        (64, 1, 1000, 64, 8),
        (1, 1, 16384, 8, 8),
        (128, 1, 256, 16, 2),
        (1, 128, 127, 1, 1),
        (1, 127, 128, 1, 1),
        (2, 16383, 16384, 4, 1),
        (2, 16384, 16383, 4, 1),
        (2, 1000, 1000, 4, 1),
        (2, 2000, 2000, 4, 1),
        (2, 3000, 3000, 4, 1),
        (1, 4000, 4000, 1, 1),
        (1, 8192, 32768+1024, 2, 1),
        (1, 8192, 16384+1024, 2, 1),
        (2, 7600, 7600, 32, 8),
    ]
    # tridao case
    + list(itertools.product(
        [9],                # batch_size
        [1, 64,  128, 256, 239, 799, 113, 113, 128, 113, 108, 256, 384, 640, 512, 1024, 1023, 1024,],       # seqlen_q
        [128, 192, 256,   203, 128, 217, 211, 256, 512, 256, 128, 256, 1024, 1024, 1023,],      # seqlen_k
        [6],                # nheads
        [6, 2, 1],          # nheads_kv
    ))
    + list(itertools.product(
        [2],                # batch_size
        [4096, 4224],       # seqlen_q
        [4096, 4224],       # seqlen_k
        [6],                # nheads
        [6, 2, 1],          # nheads_kv
    ))
)

_shape_cases_before = len(shape_cases)
shape_cases = list(dict.fromkeys(shape_cases))  # 保序去重
print(f"{'='*60}")
print(f"[test_flashmask] Shape Cases Summary:")
print(f"  - Original Count: {_shape_cases_before}")
print(f"  - Unique Count:   {len(shape_cases)}")
print(f"  - Removed:        {_shape_cases_before - len(shape_cases)}")
print(f"{'='*60}")

d_dv_cases = [
    (32, 32),
    (64, 64),
    (80, 80),
    (128, 128),
    (192, 128),
    (256, 256),
    (512, 512),
    (576, 512),
]

fa_versions = detect_fa_versions()


_POISON_DTYPES = (paddle.float16, paddle.bfloat16, paddle.float32)


@pytest.fixture(autouse=True)
def _poison_empty(monkeypatch):
    """Hand every FlashMask empty / empty_like float buffer out as NaN.

    A row the kernels never write then shows up as NaN in the outputs / gradients.
    Without this, a missed row only fails when the allocator happens to return
    non-zero memory: the rows most likely to be missed (fully masked query rows,
    key blocks no query attends) have an all-zero output / gradient, which fresh,
    driver-zeroed memory already matches.
    The forward O goes through `empty`, dQ/dK/dV through `empty_like`. Integer
    buffers (block counts, scheduler counters) are left alone.
    Only the FlashMask cutedsl path allocates through this backend.
    """
    try:
        import flashmask.backend._paddle as fm_paddle_backend
    except (ImportError, ModuleNotFoundError):
        yield
        return
    backend = fm_paddle_backend.PaddleBackend
    orig_empty = backend.empty
    orig_empty_like = backend.empty_like

    def poisoned_empty(self, shape, dtype=None):
        t = orig_empty(self, shape, dtype)
        if t.dtype in _POISON_DTYPES:
            t = paddle.full_like(t, float("nan"))
        return t

    def poisoned_empty_like(self, x, dtype=None):
        t = orig_empty_like(self, x, dtype)
        if t.dtype in _POISON_DTYPES:
            t = paddle.full_like(t, float("nan"))
        return t

    monkeypatch.setattr(backend, "empty", poisoned_empty)
    monkeypatch.setattr(backend, "empty_like", poisoned_empty_like)
    yield


def _assert_all_written(name, t):
    """With _poison_empty, NaN / inf means some rows were never written by the kernel."""
    bad = ~paddle.isfinite(t.astype(paddle.float32))
    if bool(bad.any().item()):
        idx = paddle.nonzero(bad)
        raise AssertionError(
            f"flashmask {name} has {idx.shape[0]} NaN/inf elements (never written by the "
            f"kernel?); first index (b, s, h, d) = {idx[0].tolist()}"
        )

# learnable_sink supports fp16/bf16/fp32, independent of the q/k/v dtype.
_SINK_DTYPES = [paddle.bfloat16, paddle.float16, paddle.float32]

# Generate all combinations for second param
def generate_shapes():
    # sink dtype is round-robined over the generated cases: exactly uniform (the case
    # count is a multiple of len(_SINK_DTYPES)), deterministic, adds no case, and shows
    # up in the pytest id so a failure tells you the dtype without reading the log.
    for i, (batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, nheads_startend_row_indices) in (
        enumerate(_generate_shape_params())
    ):
        yield (
            batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, nheads_startend_row_indices,
            _SINK_DTYPES[i % len(_SINK_DTYPES)],
        )


def _generate_shape_params(cases=shape_cases):
    # Columns after nheads_kv (the sink dtype of infer_shape_cases) follow the mask heads.
    for batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, *rest in cases:
        if nheads_kv == 1:
          nheads_startend_row_indices_values = [1]
        else:
          nheads_startend_row_indices_values = [1, nheads_kv]
        for nheads_startend_row_indices in nheads_startend_row_indices_values:
            yield (
                batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, nheads_startend_row_indices, *rest
            )


_MASK_GENERATORS = [
    partial(generate_none_mask, causal=False), # full
    partial(generate_none_mask, causal=True), # causal
    partial(generate_sliding_window_mask), # sliding window
    partial(generate_causal_document_mask), # causal document mask
    partial(generate_document_mask), # document mask
    partial(generate_share_question_mask), # share question mask
    partial(generate_global_sliding_window_mask), # global sliding window
    partial(generate_causal_blockwise_mask), # causal blockwise mask
    partial(generate_prefix_lm_document_mask), # prefix lm document mask
    partial(generate_prefix_lm_causal_mask), # prefix lm causal mask
    partial(generate_qk_sparse_mask), # qk-sparse mask
    partial(generate_random_eviction_mask), # random eviction mask
    partial(generate_empty_mask),
]


@pytest.mark.parametrize("dtype", [paddle.bfloat16])
@pytest.mark.parametrize("fa_version", fa_versions)
@pytest.mark.parametrize("kv_mode", ["split", "shared"])
@pytest.mark.parametrize(
    "d, dv",
    d_dv_cases,
    ids=[f"d{c[0]}-dv{c[1]}" for c in d_dv_cases]
)
@pytest.mark.parametrize(
    "batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, nheads_startend_row_indices, sink_dtype",
    list(generate_shapes())
)
@pytest.mark.parametrize("gen_startend_row_indices", _MASK_GENERATORS)
def test_flashmask(
    batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, d, dv, nheads_startend_row_indices, sink_dtype, kv_mode, fa_version, dtype, gen_startend_row_indices, softcap=0.0
):
    _check_flashmask(
        batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, d, dv, nheads_startend_row_indices,
        sink_dtype, kv_mode, fa_version, dtype, gen_startend_row_indices, train=True, softcap=softcap,
    )


def _check_flashmask(
    batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, d, dv, nheads_startend_row_indices, sink_dtype, kv_mode, fa_version, dtype, gen_startend_row_indices, train, softcap=0.0
):
    """Forward against the fp32 reference; with train=True also dQ/dK/dV/dsink.

    train=False is inference: q/k/v keep the default stop_gradient=True and there is
    no backward. It checks the LSE instead and, for seqlen_q = 1, which forward kernel
    ran (see _expect_swapab). sink_dtype None means no learnable_sink.
    """
    paddle.seed(2026)
    assert nheads % nheads_kv == 0

    # KV shared: k and v are ONE buffer (the MLA convention, v = k[..., :dv]).
    # The fa4 cutedsl big-headdim backward merges dK/dV in the kernel; the fa3
    # (SM90) cutedsl kernels compute dK and dV separately and autograd adds them
    # into k.grad. Only the (d, dv) pairs above -- anywhere else "shared" would
    # just re-run the split path with a different allocation.
    kv_shared = kv_mode == "shared"
    if kv_shared and (d, dv) not in KV_SHARED_D_DV:
        pytest.skip(f"Skipping kv shared for d{d}-dv{dv}: merge not implemented")

    startend_row_indices, causal = gen_startend_row_indices(batch_size, seqlen_q, seqlen_k, nheads_startend_row_indices)

    if (batch_size, seqlen_q, seqlen_k, nheads, nheads_kv) == (2, 7600, 7600, 32, 8) and fa_version == 3:
        pytest.skip("Skipping (2,7600,7600,32,8) on fa3 due to OOM")

    use_sink = sink_dtype is not None

    q_ref = paddle.randn(shape=[batch_size, seqlen_q, nheads, d], dtype=dtype)
    k_ref = paddle.randn(shape=[batch_size, seqlen_k, nheads_kv, d], dtype=dtype)

    q_ref.stop_gradient = not train
    k_ref.stop_gradient = not train

    def make_qkv(q_src, k_src, v_src):
        """One (q, k, v) triplet. In shared mode v is a stride-1 view onto k.

        The view is taken AFTER stop_gradient is cleared, so k is the leaf and
        autograd folds dV back into k.grad the same way the kernel's merged
        accumulator does.
        """
        q = q_src.detach().clone()
        k = k_src.detach().clone()
        q.stop_gradient = not train
        k.stop_gradient = not train
        if kv_shared:
            v = k[..., :dv]
        else:
            v = v_src.detach().clone()
            v.stop_gradient = not train
        return q, k, v

    if kv_shared:
        v_ref = k_ref[..., :dv]
        assert kv_shared_detected(k_ref, v_ref), (
            "v is not a stride-1 view onto k -- paddle materialised the slice, "
            "so the kernel's kv-shared path would not be exercised"
        )
    else:
        v_ref = paddle.randn(shape=[batch_size, seqlen_k, nheads_kv, dv], dtype=dtype)
        v_ref.stop_gradient = not train

    q_bf16, k_bf16, v_bf16 = make_qkv(q_ref, k_ref, v_ref)
    q, k, v = make_qkv(q_ref, k_ref, v_ref)

    if kv_shared:
        assert kv_shared_detected(k, v)

    attn_bias = startend_row_indices_to_attn_bias(startend_row_indices, seqlen_q, nheads, dtype, causal)

    if use_sink:
        # sink_dtype comes from the shape parametrize (round-robined in generate_shapes),
        # so it is independent of the q/k/v dtype and costs no extra case.
        print(f"learnable_sink dtype: {sink_dtype}")
        sink_ref = paddle.randn(shape=[nheads], dtype=paddle.float32).astype(sink_dtype)
        sink_bf16 = sink_ref.detach().clone()
        sink = sink_ref.detach().clone()

        sink_bf16.stop_gradient = not train
        sink_ref.stop_gradient = not train
        sink.stop_gradient = not train
    else:
        sink_ref = None
        sink_bf16 = None
        sink = None

    ref_out = attention_ref(
        q_ref,
        k_ref,
        v_ref,
        causal=causal,
        attn_bias=attn_bias,
        learnable_sink=sink_ref,
        return_p_sink=use_sink,
    )
    out_ref, attn_ref = ref_out[0], ref_out[1]
    p_sink_ref = ref_out[2] if use_sink else None

    out_bf16, attn_bf16 = attention_ref(
        q_bf16,
        k_bf16,
        v_bf16,
        causal=causal,
        attn_bias=attn_bias,
        upcast=False,
        reorder_ops=True,
        learnable_sink=sink_bf16,
    )

    # # Numerical error if we just do any arithmetic on out_ref
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    assert softcap == 0.0
    rtol = 2 if softcap == 0.0 else 3

    print(f"Paddle naive bf16 Output max diff: {(out_bf16 - out_ref).abs().max().item()}")
    print(f"Paddle naive bf16 Output mean diff: {(out_bf16 - out_ref).abs().mean().item()}")

    if fa_version == 2:
        paddle.set_flags({'FLAGS_flash_attn_version': 2})
    elif fa_version == 3:
        paddle.set_flags({'FLAGS_flash_attn_version': 3})
    elif fa_version == 4:
        paddle.set_flags({'FLAGS_flash_attn_version': 4})
    else:
        raise ValueError(
            f"Invalid flash attention version: {fa_version}"
        )

    # None: this FlashMask has no SwapAB decode kernel, so there is no path to check.
    expect_swapab = (
        None if train or not hasattr(fwd_ops, "swapab_decode_supported")
        else _expect_swapab(seqlen_q, d, dv, nheads, nheads_kv, fa_version)
    )
    with (_record_swapab() if expect_swapab is not None else contextlib.nullcontext([])) as swapab_taken:
        out, lse = flashmask_attention(
            q,
            k,
            v,
            startend_row_indices=startend_row_indices,
            causal=causal,
            return_softmax_lse=True,
            learnable_sink=sink,
        )
    print(f"flashmask Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"flashmask Output mean diff: {(out - out_ref).abs().mean().item()}")
    # if not causal:
    #     print(f"LSE max diff: {(lse - lse_ref).abs().max().item()}")
    # breakpoint()

    # Check that FlashAttention's numerical error is at most twice the numerical error
    # of a Pytorch implementation.

    _assert_all_written("out", out)
    assert (out - out_ref).abs().max().item() <= rtol * (out_bf16 - out_ref).abs().max().item() + fwd_atol

    if not train:
        if expect_swapab is not None:
            took_swapab = True in swapab_taken
            assert took_swapab == expect_swapab, (
                f"expected the {'SwapAB decode' if expect_swapab else 'main'} forward kernel, "
                f"but the {'SwapAB decode' if took_swapab else 'main'} kernel ran"
            )
        _check_lse(
            lse, q_ref, k_ref, q_bf16, k_bf16, attn_bias, causal, rtol, sink_ref,
            strict_sink=bool(expect_swapab),
        )
        paddle.device.cuda.empty_cache()
        return

    g = paddle.randn(shape=out.shape, dtype=out.dtype)
    out.backward(g)
    out_ref.backward(g)
    out_bf16.backward(g)

    for name, grad in (("dQ", q.grad), ("dK", k.grad)) + ((("dV", v.grad),) if not kv_shared else ()):
        _assert_all_written(name, grad)

    print(f"flashmask dQ max diff: {(q.grad - q_ref.grad).abs().max().item()}")
    print(f"flashmask dK max diff: {(k.grad - k_ref.grad).abs().max().item()}")
    print(f"flashmask dQ mean diff: {(q.grad - q_ref.grad).abs().mean().item()}")
    print(f"flashmask dK mean diff: {(k.grad - k_ref.grad).abs().mean().item()}")

    print(f"Paddle naive bf16 dQ max diff: {(q_bf16.grad - q_ref.grad).abs().max().item()}")
    print(f"Paddle naive bf16 dK max diff: {(k_bf16.grad - k_ref.grad).abs().max().item()}")
    print(f"Paddle naive bf16 dQ mean diff: {(q_bf16.grad - q_ref.grad).abs().mean().item()}")
    print(f"Paddle naive bf16 dK mean diff: {(k_bf16.grad - k_ref.grad).abs().mean().item()}")

    if not kv_shared:
        print(f"flashmask dV max diff: {(v.grad - v_ref.grad).abs().max().item()}")
        print(f"flashmask dV mean diff: {(v.grad - v_ref.grad).abs().mean().item()}")
        print(f"Paddle naive bf16 dV max diff: {(v_bf16.grad - v_ref.grad).abs().max().item()}")
        print(f"Paddle naive bf16 dV mean diff: {(v_bf16.grad - v_ref.grad).abs().mean().item()}")

    dq_atol = 2 * (q_ref.grad + 0.3 - 0.3 - q_ref.grad).abs().max().item() + (0 if softcap == 0 else 3e-4)
    assert (q.grad - q_ref.grad).abs().max().item() <= rtol * (q_bf16.grad - q_ref.grad).abs().max().item() + dq_atol
    # In shared mode k is the only leaf, so k.grad already carries dK + dV: the
    # kernel merges them into one accumulator and returns an all-zero dv, and
    # autograd's slice_grad scatters that zero dv back into the same buffer. The
    # dK check below is therefore the dKV check; v.grad does not exist.
    dk_atol = 2 * (k_ref.grad + 0.3 - 0.3 - k_ref.grad).abs().max().item() + (0 if softcap == 0 else 3e-4)
    assert (k.grad - k_ref.grad).abs().max().item() <= rtol * (k_bf16.grad - k_ref.grad).abs().max().item() + dk_atol
    if not kv_shared:
        dv_atol = 2 * (v_ref.grad + 0.3 - 0.3 - v_ref.grad).abs().max().item() + (0 if softcap == 0 else 3e-4)
        assert (v.grad - v_ref.grad).abs().max().item() <= rtol * (v_bf16.grad - v_ref.grad).abs().max().item() + dv_atol

    if use_sink:
        assert sink.grad.dtype == sink_dtype, (
            f"dsink dtype {sink.grad.dtype} != sink dtype {sink_dtype}"
        )
        assert bool(paddle.isfinite(sink.grad.astype(paddle.float32)).all().item()), (
            f"dsink has inf/nan (sink dtype={sink_dtype}): {sink.grad}"
        )
        print(f"flashmask dSink max diff: {(sink.grad - sink_ref.grad).abs().max().item()}")
        print(f"flashmask dSink mean diff: {(sink.grad - sink_ref.grad).abs().mean().item()}")
        print(f"Paddle naive bf16 dSink max diff: {(sink_bf16.grad - sink_ref.grad).abs().max().item()}")
        print(f"Paddle naive bf16 dSink mean diff: {(sink_bf16.grad - sink_ref.grad).abs().mean().item()}")

        # The dominant dsink error is the bf16 rounding of O inside the kernel's
        # dpsum = sum_d O*dO: the kernel consumes the bf16-stored O while the
        # autograd reference differentiates the fp32 attention graph. Element
        # roundings are ~independent, so combine per-head by quadrature instead
        # of the linear bound sum p*|delta| (that one over-estimates by ~sqrt(N)
        # and goes loose on large shapes). Add an fp32 accumulation term and the
        # 1-ulp rounding of the sink-dtype gradient.
        U = {paddle.bfloat16: 2**-8, paddle.float16: 2**-11, paddle.float32: 2**-24}
        EPS32 = 2**-23

        # no_grad: out_ref still requires grad, so without it every temporary below
        # stays pinned by the autograd graph until the test returns (og alone is
        # b*sq*h*dv fp32, ~3 GB for the 2840-batch dv512 case).
        with paddle.no_grad():
            og = out_ref.astype("float32") * g.astype("float32")             # (b, sq, h, dv)
            abs_row = og.abs().sum(-1).transpose([0, 2, 1])                  # (b, h, sq)
            sq_row = (og * og).sum(-1).transpose([0, 2, 1])                  # (b, h, sq)
            del og
            p = p_sink_ref.astype("float32")                                 # (b, h, sq)
            sigma = U[dtype] / math.sqrt(3.0) * (p * p * sq_row).sum(axis=[0, 2]).sqrt()  # (h,)
            abs_sum = (p * abs_row).sum(axis=[0, 2])                         # (h,)
            ref = sink_ref.grad.astype("float32")                            # (h,)

            dsink_diff = (sink.grad.astype("float32") - ref).abs()
            dsink_tol = 8 * sigma + 16 * EPS32 * abs_sum + 2 * U[sink_dtype] * ref.abs()
            dsink_ratio = dsink_diff / paddle.clip(sigma, min=1e-30)
            # Report the head furthest past its own tolerance, not independent maxima.
            worst = int((dsink_diff - dsink_tol).argmax().item())
        print(f"dsink diff/sigma max: {dsink_ratio.max().item():.2f} (head {int(dsink_ratio.argmax().item())})")
        assert bool((dsink_diff <= dsink_tol).all().item()), (
            f"dsink mismatch (sink dtype={sink_dtype}), worst head {worst}: "
            f"diff={dsink_diff[worst].item():.6f} > tol={dsink_tol[worst].item():.6f} "
            f"(sigma={sigma[worst].item():.6f}, diff/sigma={dsink_ratio[worst].item():.2f}); "
            f"{int((dsink_diff > dsink_tol).sum().item())}/{dsink_diff.shape[0]} heads over tolerance"
        )

    paddle.device.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Inference: forward only, q/k/v at the default stop_gradient=True. On SM100 a
# seqlen_q = 1 call takes the SwapAB decode kernel; the controls below take the
# main kernel.
# ---------------------------------------------------------------------------

# (d, dv) pairs the SwapAB decode kernel supports.
SWAPAB_D_DV = ((128, 128), (192, 128), (256, 256), (512, 512), (576, 512))

# Marks an infer_shape_cases row without learnable_sink. An object (not None) keeps the
# pytest id "sink_dtype<i>", which conftest's _ID_RE parses.
NO_SINK = object()


def _expect_swapab(seqlen_q, d, dv, nheads, nheads_kv, fa_version):
    """Whether this inference call should take the SwapAB decode kernel."""
    qhpk = nheads // nheads_kv
    return (
        fa_version == 4
        and paddle.device.cuda.get_device_capability()[0] == 10
        and seqlen_q == 1
        and (d, dv) in SWAPAB_D_DV
        # O of all the query heads of one KV head must fit in TMEM.
        and qhpk <= (16 if dv == 512 else 32)
    )


@contextlib.contextmanager
def _record_swapab():
    """Record what each swapab_decode_supported call in _flash_attn_fwd returns.

    It is the last condition of the SwapAB branch, so True means the branch ran.
    """
    real = fwd_ops.swapab_decode_supported
    taken = []

    def spy(*args, **kwargs):
        ok = real(*args, **kwargs)
        taken.append(bool(ok))
        return ok

    with mock.patch.object(fwd_ops, "swapab_decode_supported", spy):
        yield taken


def _lse_ref(q, k, attn_bias, causal, upcast, sink=None):
    """(b, h, sq) natural-log LSE of the masked scores, and the rows with every key masked.

    upcast=False is the naive low-precision run: the scores are rounded to the input
    dtype, with k scaled first as attention_ref(reorder_ops=True) does. A learnable sink
    (h,) is one more score per head, as in attention_ref, so no row is then empty.
    """
    seqlen_q, seqlen_k, d = q.shape[1], k.shape[1], q.shape[-1]
    qhpk = q.shape[2] // k.shape[2]
    if upcast:
        q, k = q.astype(paddle.float32), k.astype(paddle.float32)
    q = q.transpose([0, 2, 1, 3])
    k = paddle.repeat_interleave(k.transpose([0, 2, 1, 3]), qhpk, axis=1)
    scale = 1.0 / math.sqrt(d)
    if upcast:
        scores = paddle.matmul(q * scale, k, transpose_y=True)
    else:
        scores = paddle.matmul(q, k * scale, transpose_y=True).astype(paddle.float32)
    if causal:
        # bottom-right aligned, as in attention_ref
        row = paddle.arange(seqlen_q).reshape([seqlen_q, 1])
        col = paddle.arange(seqlen_k).reshape([1, seqlen_k])
        scores = scores.masked_fill(col > row + seqlen_k - seqlen_q, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias.astype(paddle.float32)
    if sink is not None:
        b, h = scores.shape[0], scores.shape[1]
        sink_col = sink.astype(paddle.float32).reshape([1, h, 1, 1]).expand([b, h, seqlen_q, 1])
        scores = paddle.concat([scores, sink_col], axis=-1)
    empty = (scores == float("-inf")).all(axis=-1)
    lse = paddle.logsumexp(scores.masked_fill(empty.unsqueeze(-1), 0.0), axis=-1)
    return lse.masked_fill(empty, float("-inf")), empty


def _check_lse(
    lse, q_ref, k_ref, q_bf16, k_bf16, attn_bias, causal, rtol, sink=None, strict_sink=True
):
    """LSE within rtol * the naive low-precision error; -inf where every key is masked.

    With a sink the LSE includes it. strict_sink=False (main kernel) also accepts -inf
    for a row with every key masked: the main kernel skips a fully masked tile and never
    adds the sink there (its O is 0 either way). SwapAB must write LSE = sink.
    """
    lse_ref, empty = _lse_ref(q_ref, k_ref, attn_bias, causal, upcast=True, sink=sink)
    lse_naive, _ = _lse_ref(q_bf16, k_bf16, attn_bias, causal, upcast=False, sink=sink)
    assert list(lse.shape) == list(lse_ref.shape), f"lse shape {lse.shape} != {lse_ref.shape}"
    # NaN also flags an LSE entry the kernel never wrote (_poison_empty).
    assert not bool(paddle.isnan(lse).any().item()), "flashmask lse has NaN"
    assert bool((lse.masked_select(empty) == float("-inf")).all().item()), (
        "flashmask lse is not -inf for a fully masked row"
    )
    keep = ~empty
    if sink is not None and not strict_sink:
        _, keys_empty = _lse_ref(q_ref, k_ref, attn_bias, causal, upcast=True)
        keep = keep & ~(keys_empty & (lse == float("-inf")))
    if bool(keep.any().item()):
        err = (lse - lse_ref).abs().masked_select(keep).max().item()
        naive_err = (lse_naive - lse_ref).abs().masked_select(keep).max().item()
        print(f"flashmask LSE max diff: {err}, naive low-precision: {naive_err}")
        assert err <= rtol * naive_err + 1e-3, f"lse max diff {err} > {rtol} * {naive_err} + 1e-3"

# batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, sink_dtype
infer_shape_cases = [
    # SwapAB decode on SM100. Short and odd seqlen_k, long KV (split over several CTAs),
    # a large batch (one split), and 1 .. 32 query heads per KV head.
    (1, 1, 1, 8, 1, NO_SINK),
    (4, 1, 127, 16, 4, NO_SINK),
    (2, 1, 128, 32, 1, NO_SINK),  # 32 query heads per KV head: main kernel at dv 512
    (3, 1, 129, 16, 16, NO_SINK),
    (8, 1, 1000, 64, 8, NO_SINK),
    (1, 1, 16384, 16, 1, NO_SINK),
    (2, 1, 32768 + 3, 8, 4, NO_SINK),
    (128, 1, 256, 16, 1, NO_SINK),
    (2, 1, 4097, 128, 4, NO_SINK),
    # learnable_sink on SwapAB: one split, 32 splits (sink on split 0 only), 4 splits with
    # GQA (sink indexed per query head), MHA
    (2, 1, 1000, 16, 2, paddle.bfloat16),
    (1, 1, 16384, 16, 1, paddle.float16),
    (2, 1, 4097, 32, 4, paddle.float32),
    (1, 1, 129, 8, 8, paddle.float32),
    # main kernel: 64 query heads per KV head, without and with learnable_sink
    (2, 1, 300, 64, 1, NO_SINK),
    (2, 1, 300, 64, 1, paddle.bfloat16),
]

# d80 has no SwapAB kernel and takes the main kernel.
infer_d_dv_cases = list(SWAPAB_D_DV) + [(80, 80)]


@pytest.mark.parametrize("dtype", [paddle.bfloat16])
@pytest.mark.parametrize("fa_version", fa_versions)
@pytest.mark.parametrize("kv_mode", ["split", "shared"])
@pytest.mark.parametrize(
    "d, dv",
    infer_d_dv_cases,
    ids=[f"d{c[0]}-dv{c[1]}" for c in infer_d_dv_cases]
)
@pytest.mark.parametrize(
    "batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, nheads_startend_row_indices, sink_dtype",
    list(_generate_shape_params(infer_shape_cases))
)
@pytest.mark.parametrize("gen_startend_row_indices", _MASK_GENERATORS)
def test_flashmask_infer(
    batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, d, dv, nheads_startend_row_indices, sink_dtype, kv_mode, fa_version, dtype, gen_startend_row_indices, softcap=0.0
):
    if seqlen_k < 8 and gen_startend_row_indices.func in (generate_qk_sparse_mask, generate_random_eviction_mask):
        pytest.skip(f"{gen_startend_row_indices.func.__name__} needs seqlen_k >= 8")
    _check_flashmask(
        batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, d, dv, nheads_startend_row_indices,
        None if sink_dtype is NO_SINK else sink_dtype, kv_mode, fa_version, dtype,
        gen_startend_row_indices, train=False, softcap=softcap,
    )