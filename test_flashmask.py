import os
import math
import itertools
import pytest
from einops import rearrange, repeat
import paddle
try:
    from flashmask.cute.interface import flashmask_attention
except (ImportError, ModuleNotFoundError):
    # Note(umiswing): comment it out if you really want to test in the old way
    assert False
    from paddle.nn.functional.flash_attention import flashmask_attention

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
from test_util import (
    attention_ref,
    detect_fa_versions,
    kv_shared_detected,
    KV_SHARED_D_DV,
    SWAPAB_AVAILABLE,
    SWAPAB_D_DV,
    assert_all_written,
    check_lse,
    expect_swapab,
    poison_empty_buffers,
    record_swapab,
)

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


@pytest.fixture(autouse=True)
def _poison_empty():
    """Hand every FlashMask empty / empty_like float buffer out as NaN (see test_util.py).

    A row the kernels never write then shows up as NaN in the outputs / gradients.
    """
    with poison_empty_buffers():
        yield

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
    ran (see test_util.expect_swapab). sink_dtype None means no learnable_sink.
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

    # Only the fa4 cutedsl kernels handle head_dim > 256 (the big-headdim kernels);
    # fa3 (SM90) has no such kernel and would assert (see _is_valid_flash_dims).
    if fa_version != 4 and max(d, dv) > 256:
        pytest.skip(f"Skipping d{d}-dv{dv} on fa{fa_version}: head_dim > 256 is fa4 only")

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
    swapab_expected = (
        None if train or not SWAPAB_AVAILABLE
        else expect_swapab(seqlen_q, d, dv, nheads, nheads_kv, fa_version)
    )
    with record_swapab() as swapab_taken:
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

    assert_all_written("out", out)
    assert (out - out_ref).abs().max().item() <= rtol * (out_bf16 - out_ref).abs().max().item() + fwd_atol

    if not train:
        if swapab_expected is not None:
            took_swapab = True in swapab_taken
            assert took_swapab == swapab_expected, (
                f"expected the {'SwapAB decode' if swapab_expected else 'main'} forward kernel, "
                f"but the {'SwapAB decode' if took_swapab else 'main'} kernel ran"
            )
        check_lse(
            lse, q_ref, k_ref, q_bf16, k_bf16, attn_bias, causal, rtol, sink_ref,
            strict_sink=bool(swapab_expected),
        )
        paddle.device.cuda.empty_cache()
        return

    g = paddle.randn(shape=out.shape, dtype=out.dtype)
    out.backward(g)
    out_ref.backward(g)
    out_bf16.backward(g)

    for name, grad in (("dQ", q.grad), ("dK", k.grad)) + ((("dV", v.grad),) if not kv_shared else ()):
        assert_all_written(name, grad)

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

# Marks an infer_shape_cases row without learnable_sink. An object (not None) keeps the
# pytest id "sink_dtype<i>", which conftest's _ID_RE parses.
NO_SINK = object()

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
    # Long KV, 8 query heads: MHA / GQA / MQA, run over every (d, dv) including the
    # SM100 big-head-dim kernels.
    (1, 1, 16384, 8, 8, NO_SINK),
    (3, 1, 16385, 8, 2, NO_SINK),
    (2, 1, 16383, 8, 1, NO_SINK),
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


@pytest.mark.parametrize(
    "seqlen_q, seqlen_k",
    [
        (1, 128),  # SwapAB decode kernel
        (2, 128),  # main kernel
        (1, 32768 + 3),  # SwapAB decode with KV split over several CTAs
        (2, 32768 + 3),  # main kernel with split-KV and the combine pass
    ],
    ids=["swapab-decode", "main", "swapab-decode-split-kv", "main-split-kv"],
)
def test_flashmask_infer_dominant_sink(seqlen_q, seqlen_k):
    cap = paddle.device.cuda.get_device_capability()[0]
    if not fa_versions or cap not in (9, 10):
        pytest.skip("requires an SM90 (fa3) or SM100 (fa4) FlashMask forward")
    # The SM90 forward has no split-KV (flashmask/cute/ops/fwd.py asserts), so only SM100
    # runs the long-KV cases that go through the split-KV combine.
    if cap == 9 and seqlen_k > 1024:
        pytest.skip("SM90 forward has no split-KV; the combine pass is SM100-only")
    # Only seqlen_q=1 on SM100 needs the SwapAB decode kernel. The main kernel has the same
    # sink fold (apply_learnable_sink: SM100's correction epilogue, SM90's Softmax.finalize),
    # so seqlen_q=2 keeps covering the overflow on a build without SwapAB, and SM90 runs
    # every case on the main kernel.
    if cap == 10 and seqlen_q == 1 and not SWAPAB_AVAILABLE:
        pytest.skip("requires a FlashMask with the SwapAB decode kernel")
    # fa3 on SM90, fa4 on SM100: the same apply_learnable_sink fold backs both forwards.
    paddle.set_flags({"FLAGS_flash_attn_version": fa_versions[0]})
    q = paddle.zeros([1, seqlen_q, 8, 128], dtype=paddle.bfloat16)
    k = paddle.zeros([1, seqlen_k, 1, 128], dtype=paddle.bfloat16)
    v = paddle.ones_like(k)
    sink = paddle.full([8], 100.0, dtype=paddle.float32)

    with record_swapab() as taken:
        out, lse = flashmask_attention(q, k, v, learnable_sink=sink, return_softmax_lse=True)
    if SWAPAB_AVAILABLE and cap == 10:
        assert (True in taken) == (seqlen_q == 1)
    # All seqlen_k KV logits are zero. log(exp(100) + seqlen_k) rounds to 100 in fp32,
    # but exp(100 - max_kv) overflows if sink normalization uses the KV maximum. Long
    # KV also sends the partial rows through the split-KV combine (sink on split 0).
    assert bool(paddle.isfinite(lse).all().item()), f"dominant sink produced LSE {lse.tolist()}"
    assert (lse - 100.0).abs().max().item() < 1e-4
    # The sink has no value vector, so O is ~seqlen_k * exp(-100) = 0.
    assert bool(paddle.isfinite(out).all().item()), "dominant sink produced a non-finite O"
    assert out.abs().max().item() < 1e-3


def _fold_sink_f32(row_max_log2, row_sum, sink_val):
    """float32 scalar mirror of flashmask/cute/softmax.py: apply_learnable_sink.

    max_offset = 0 and empty_row_sum = 1 (no FP8). Returns (max, sum, correction);
    the accumulated output numerator must be multiplied by the correction.
    """
    import numpy as np

    f32 = np.float32
    with np.errstate(over="ignore", invalid="ignore"):
        sink_log2 = f32(sink_val) * f32(math.log2(math.e))
        correction = f32(1.0)
        if sink_log2 > row_max_log2:
            correction = f32(np.exp2(f32(row_max_log2 - sink_log2)))
            row_sum = f32(row_sum * correction + f32(1.0))
            row_max_log2 = sink_log2
        elif sink_log2 != f32(-math.inf):
            row_sum = f32(row_sum + np.exp2(f32(sink_log2 - row_max_log2)))
    return row_max_log2, row_sum, correction


def _sink_case_reference(scores, sink):
    """Exact float64 softmax with the sink as one extra zero-value logit.

    Returns (lse, o) where o = sum_j p_j v_j with v = 1 (so o = 1 unless empty).
    """
    m = max([sink] + list(scores))
    if m == -math.inf:
        return -math.inf, 0.0
    denom = math.exp(sink - m) + sum(math.exp(x - m) for x in scores)
    return m + math.log(denom), sum(math.exp(x - m) for x in scores) / denom


@pytest.mark.parametrize(
    "scores, sink",
    [
        ([], 100.0),  # empty row, finite sink: LSE = sink, O = 0
        ([], -math.inf),  # empty row, no sink: LSE = -inf, O = 0
        ([0.0] * 128, -1.0),  # sink below the KV max: correction 1
        ([0.0] * 128, 100.0),  # dominant sink: exp2(100*log2e - 0) overflows fp32
        ([0.0] * 128, 0.0),  # sink exactly at the KV max
    ],
    ids=["empty-sink", "empty-no-sink", "sink-below-max", "dominant-sink", "sink-at-max"],
)
def test_apply_learnable_sink_scalar_cpu(scores, sink):
    import numpy as np

    f32 = np.float32
    log2e = f32(math.log2(math.e))
    # KV-only online-softmax statistics, as the kernels accumulate them.
    if scores:
        row_max_log2 = f32(max(scores)) * log2e
        with np.errstate(over="ignore"):
            row_sum = f32(sum(np.exp2(f32(x) * log2e - row_max_log2) for x in scores))
        numerator = f32(sum(np.exp2(f32(x) * log2e - row_max_log2) for x in scores))  # v = 1
    else:
        row_max_log2, row_sum, numerator = f32(-math.inf), f32(0.0), f32(0.0)

    row_max_log2, row_sum, correction = _fold_sink_f32(row_max_log2, row_sum, sink)
    if row_sum == 0:
        lse, o = f32(-math.inf), f32(0.0)
    else:
        lse = f32((row_max_log2 + f32(math.log2(row_sum))) * f32(math.log(2.0)))
        o = f32(numerator * correction / row_sum)

    lse_ref, o_ref = _sink_case_reference(scores, sink)
    if math.isfinite(lse_ref):
        assert abs(float(lse) - lse_ref) < 1e-4, f"LSE {float(lse)} vs {lse_ref}"
    else:
        assert lse == f32(-math.inf), f"LSE {float(lse)} should be -inf"
    assert abs(float(o) - o_ref) < 1e-4, f"O numerator scaling: {float(o)} vs {o_ref}"

    # The old fold exp2(sink*log2e - max_kv*log2e) is the overflow being fixed.
    if scores and sink > max(scores):
        with np.errstate(over="ignore"):
            assert np.exp2(f32(sink) * log2e - f32(max(scores)) * log2e) == f32(math.inf)