import contextlib
import math
from unittest import mock

from einops import rearrange, repeat
import paddle
import numpy as np

try:
    import flashmask.cute.ops.fwd as fwd_ops
except (ImportError, ModuleNotFoundError):
    # An older FlashMask build with no SwapAB decode kernel.
    fwd_ops = None

def detect_fa_versions():
    # Auto-select fa version by GPU arch:
    #   Hopper   (H-series, sm90)          -> fa3
    #   Blackwell(B-series, sm100)         -> fa4
    #   other                              -> fa2
    try:
        major = paddle.device.cuda.get_device_capability()[0]
        if major >= 10:
            versions = [4]
        elif major >= 9:
            versions = [3]
        else:
            versions = [2]
    except Exception:
        versions = [2]
    print(f"[detect_fa_versions] auto-detected fa_versions={versions}")
    return versions


# KV shared is only implemented for these (d, dv): the backward merges dK and dV
# into one accumulator, which needs a chunk layout that covers both axes.
KV_SHARED_D_DV = ((512, 512), (576, 512))

# Large head dims run the SM100 (fa4) big-headdim kernels only -- see
# _is_valid_flash_dims in flash_mask/cute/interface.py.
BIG_D_DV = ((512, 512), (576, 512))


def kv_shared_detected(k, v):
    """Whether the backward will take its kv-shared path for these two tensors.

    Verbatim the predicate in flash_mask/cute/interface.py:1283-1293 minus the
    (d, dv) gate. Mirrored here so a test can ASSERT which path it exercised:
    if paddle ever materialises ``k[..., :dv]`` as a copy, the merge would
    silently not run and the test would pass while covering nothing.
    """
    try:
        same_storage = k.data_ptr() == v.data_ptr()
    except (AttributeError, RuntimeError):
        return False
    return (
        same_storage
        and k.dtype == v.dtype
        and list(k.shape[:-1]) == list(v.shape[:-1])
        and v.shape[-1] <= k.shape[-1]
        and tuple(k.strides) == tuple(v.strides)
    )


def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(-1, -1),  # -1 means infinite window size
    sink_token_length=0,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
):
    row_idx = rearrange(paddle.arange(seqlen_q, dtype=paddle.int64), "s -> s 1")
    col_idx = paddle.arange(seqlen_k, dtype=paddle.int64)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = paddle.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    if window_size[0] < 0:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = paddle.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        return paddle.logical_or(
            col_idx > paddle.minimum(row_idx + sk - sq + window_size[1], sk),
            paddle.logical_and(col_idx < row_idx + sk - sq - window_size[0], col_idx >= sink_token_length),
        )

def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    qv=None,
    q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1),  # -1 means infinite window size
    attention_chunk=0,
    sink_token_length=0,
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    intermediate_dtype=None,
    softmax_scale=None,
    learnable_sink=None,
    return_p_sink=False,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k: (batch_size, seqlen_k, nheads, head_dim)
        v: (batch_size, seqlen_k, nheads, head_dim_v)
        qv: (batch_size, seqlen_q, nheads, head_dim_v)
        query_padding_mask: (batch_size, seqlen_q)
        key_padding_mask: (batch_size, seqlen_k)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        dropout_p: float
        dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k)
        causal: whether to apply causal masking
        upcast: whether to cast all inputs to fp32, do all computation in fp32, then cast
            output back to fp16/bf16.
        reorder_ops: whether to change the order of operations (scaling k instead of scaling k, etc.)
            without changing the math. This is to estimate the numerical error from operation
            reordering.
    Output:
        output: (batch_size, seqlen_q, nheads, head_dim_v)
        attention: (batch_size, nheads, seqlen_q, seqlen_k), softmax after dropout
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q = paddle.cast(q, paddle.float32)
        k = paddle.cast(k, paddle.float32)
        v = paddle.cast(v, paddle.float32)
        if qv is not None:
            qv = paddle.cast(qv, paddle.float32)
        if learnable_sink is not None:
            learnable_sink = paddle.cast(learnable_sink, paddle.float32)

    if q_descale is not None:
        assert False
        q_descale = repeat(q_descale, "b h -> b 1 (h g) 1", g=q.shape[2] // k.shape[2])
        q = (q.cast(paddle.float32) * q_descale).cast(q.dtype)
        qv = (qv.cast(paddle.float32) * q_descale).cast(qv.dtype) if qv is not None else None

    if k_descale is not None:
        assert False
        k = (k.cast(paddle.float32) * rearrange(k_descale, "b h -> b 1 h 1")).cast(k.dtype)

    if v_descale is not None:
        assert False
        v = (v.cast(paddle.float32) * rearrange(v_descale, "b h -> b 1 h 1")).cast(v.dtype)

    seqlen_q, seqlen_k = q.shape[1], k.shape[1]

    # (batch_size, seqlen, nheads, head_dim) -> (batch_size, nheads, seqlen, head_dim)
    q = paddle.transpose(q, [0, 2, 1, 3])
    k = paddle.transpose(k, [0, 2, 1, 3])
    v = paddle.transpose(v, [0, 2, 1, 3])

    k = repeat(k, "b h s d -> b (h g) s d", g=q.shape[1] // k.shape[1])
    v = repeat(v, "b h s d -> b (h g) s d", g=q.shape[1] // v.shape[1])
    if attn_bias is not None:
        attn_bias = repeat(attn_bias, "b h s d -> b (h g) s d ", g=q.shape[1] // attn_bias.shape[1])

    d = q.shape[-1]
    dv = v.shape[-1]
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d if qv is None else d + dv)

    if not reorder_ops:
        scores = paddle.matmul(q * softmax_scale, k, transpose_y=True)
    else:
        scores = paddle.matmul(q, k * softmax_scale, transpose_y=True)

    if qv is not None:
        assert False
        scores = scores + paddle.matmul(qv * softmax_scale, v, transpose_y=True)

    if softcap > 0:
        assert False
        scores = paddle.tanh(scores / softcap) * softcap

    if key_padding_mask is not None:
        assert False
        scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
    local_mask = None

    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            sink_token_length,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
        )
    if attention_chunk > 0:
        assert False
        chunk_mask = construct_chunk_mask(
            seqlen_q,
            seqlen_k,
            attention_chunk,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
        local_mask = paddle.logical_or(local_mask, chunk_mask) if local_mask is not None else chunk_mask

    if local_mask is not None:
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias.cast(paddle.float32)
        # print("scores:", scores[0,0,0,:])
        # when all values in a line of attn_bias are -inf, setting value in this line to a very small value
        # to prevend softmax giving nan output
        all_inf_mask = (attn_bias == -np.inf).all(axis=-1, keepdim=True)
        scores = paddle.where(all_inf_mask, paddle.full_like(scores, -1e9), scores)

    if learnable_sink is not None:
        sink = learnable_sink.reshape([1, -1, 1, 1]).cast(scores.dtype).expand(
            [scores.shape[0], -1, scores.shape[2], -1]
        )
        scores = paddle.concat([scores, sink], axis=-1)
        attention_full = paddle.nn.functional.softmax(scores, axis=-1)  # fp32
        attention = attention_full[..., :-1].cast(v.dtype)
    else:
        attention = paddle.nn.functional.softmax(scores, axis=-1).cast(v.dtype)

    if attn_bias is not None:
        # when all values in a line of attn_bias are -inf, we setting value in this line to a very small value
        # to prevend softmax giving nan output, however, after softmax, values in this line become 1/seqlen,
        # so setting them to 0 after softmax
        attention = paddle.where(all_inf_mask, paddle.zeros_like(attention), attention)

    # We want to mask here so that the attention matrix doesn't have any NaNs
    # Otherwise we'll get NaN in dV
    if query_padding_mask is not None:
        assert False
        attention = attention.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)

    # Without this we might get NaN in dv
    if key_padding_mask is not None:
        assert False
        attention = attention.masked_fill(rearrange(~key_padding_mask, "b s -> b 1 1 s"), 0.0)
    # Some rows might be completely masked out so we fill them with zero instead of NaN
    if local_mask is not None:
        attention = attention.masked_fill(paddle.all(local_mask, axis=-1, keepdim=True), 0.0)
    dropout_scaling = 1.0 / (1 - dropout_p)
    # attention_drop = attention.masked_fill(~dropout_mask, 0.0) * dropout_scaling
    # output = paddle.matmul(attention_drop, v, transpose_y=True)
    if dropout_mask is not None:
        assert False
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    if intermediate_dtype is not None:
        attention_drop = attention_drop.cast(intermediate_dtype).cast(attention_drop.dtype)
    output = paddle.matmul(attention_drop, v * dropout_scaling)
    output = paddle.transpose(output, [0, 2, 1, 3])
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    if return_p_sink:
        assert learnable_sink is not None, "return_p_sink requires learnable_sink"
        p_sink = attention_full[..., -1].cast(paddle.float32)   # fp32, unrounded sink column
        return output.cast(dtype=dtype_og), attention.cast(dtype=dtype_og), p_sink
    return output.cast(dtype=dtype_og), attention.cast(dtype=dtype_og)


#blockmask utils
def random_blockmask(shape, dtype='int32',is_causal=False, ref_q = None):
    # 随机生成 0/1 mask
    mask = paddle.randint(0, 2, shape, dtype=paddle.int32)
    B, S, Q, K = shape
    return mask

def flashmask_to_densemask(startend_row_indices, seqlen_q, nheads, causal=True):
    if startend_row_indices is None:
        return None
    bz, num_head, seqlen_k, bound_num = startend_row_indices.shape
    assert nheads % num_head == 0
    m = paddle.ones((bz, num_head, seqlen_q, seqlen_k), dtype=paddle.int32)
    has_end = (causal and bound_num == 2) or ((not causal) and bound_num == 4)
    for bi in range(bz):
        for hi in range(num_head):
            for j in range(seqlen_k):
                downstart = startend_row_indices[bi, hi, j, 0]
                if has_end:
                    downend = startend_row_indices[bi, hi, j, 1]
                    m[bi, hi, downstart:downend, j] = 0
                else:
                    m[bi, hi, downstart:, j] = 0
                if causal:
                    # from flash-attention 2.1 and in flash-attention 3, If seqlen_q != seqlen_k and causal=True,
                    # the causal mask is aligned to the bottom right corner of the attention matrix,
                    # instead of the top-left corner.
                    # See: https://github.com/Dao-AILab/flash-attention?tab=readme-ov-file#21-change-behavior-of-causal-flag
                    m[bi, hi, :max(0, j - (seqlen_k - seqlen_q)), j] = 0
                else:
                    if has_end:
                        upstart = startend_row_indices[bi, hi, j, 2]
                        upend = startend_row_indices[bi, hi, j, 3]
                        m[bi, hi, upstart:upend, j] = 0
                    else:
                        upend = startend_row_indices[bi, hi, j, 1]
                        m[bi, hi, :upend, j] = 0
    m = paddle.repeat_interleave(x=m, repeats=nheads // num_head, axis=1)
    m = m.astype(paddle.bool)
    return m

def blockmask_to_densemask(blockmask, q_len, k_len, dtype, causal=True):
    """
    Args:
        blockmask: [b, s, q_blocks, k_blocks]  (0/1 mask, 1表示masked, 0表示可见)
        q_len: int, query序列长度
        k_len: int, key序列长度
        dtype: paddle.float32等
        causal: bool, 是否加自回归遮挡

    Returns:
        densemask: [b, s, q_len, k_len]，可直接用于attention
    """
    if blockmask is None:
        return None
    bz, num_head, q_blocks, k_blocks = blockmask.shape
    block_q = 128
    block_k = 128

    # 1. 展开到[bs, s, q_len, k_len]
    densemask = blockmask.astype(dtype).repeat_interleave(block_q, axis=2).repeat_interleave(block_k, axis=3)
    densemask = densemask[:, :, :q_len, :k_len]
    # print(densemask)

    return densemask.astype(paddle.bool)


# ---------------------------------------------------------------------------
# NaN-poisoned allocations: a row the kernels never write surfaces as NaN
# ---------------------------------------------------------------------------

POISON_DTYPES = (paddle.float16, paddle.bfloat16, paddle.float32)


@contextlib.contextmanager
def poison_empty_buffers():
    """Hand every FlashMask empty / empty_like float buffer out as NaN.

    A row the kernels never write then shows up as NaN in the outputs / gradients.
    Without this, a missed row only fails when the allocator happens to return
    non-zero memory: the rows most likely to be missed (fully masked query rows,
    key blocks no query attends) have an all-zero output / gradient, which fresh,
    driver-zeroed memory already matches.
    The forward O goes through `empty`, dQ/dK/dV through `empty_like`. Integer
    buffers (block counts, scheduler counters) are left alone.
    Only the FlashMask cutedsl path allocates through this backend.

    Yields whether poisoning is active: False when this FlashMask build has no
    flashmask.backend, in which case nothing is patched.
    """
    try:
        import flashmask.backend._paddle as fm_paddle_backend
    except (ImportError, ModuleNotFoundError):
        yield False
        return
    backend = fm_paddle_backend.PaddleBackend
    orig_empty, orig_empty_like = backend.empty, backend.empty_like

    def poisoned_empty(self, shape, dtype=None):
        t = orig_empty(self, shape, dtype)
        if t.dtype in POISON_DTYPES:
            t = paddle.full_like(t, float("nan"))
        return t

    def poisoned_empty_like(self, x, dtype=None):
        t = orig_empty_like(self, x, dtype)
        if t.dtype in POISON_DTYPES:
            t = paddle.full_like(t, float("nan"))
        return t

    backend.empty = poisoned_empty
    backend.empty_like = poisoned_empty_like
    try:
        yield True
    finally:
        backend.empty, backend.empty_like = orig_empty, orig_empty_like


def assert_all_written(name, t):
    """With poison_empty_buffers, NaN / inf means some rows were never written by the kernel."""
    bad = ~paddle.isfinite(t.astype(paddle.float32))
    if bool(bad.any().item()):
        idx = paddle.nonzero(bad)
        raise AssertionError(
            f"flashmask {name} has {idx.shape[0]} NaN/inf elements (never written by the "
            f"kernel?); first index (b, s, h, d) = {idx[0].tolist()}"
        )


# ---------------------------------------------------------------------------
# Which SM100 forward kernel a call takes (SwapAB decode vs the main kernel)
# ---------------------------------------------------------------------------

# (d, dv) pairs the SwapAB decode kernel supports.
SWAPAB_D_DV = ((128, 128), (192, 128), (256, 256), (512, 512), (576, 512))

# False for an older FlashMask build whose forward has no SwapAB decode kernel.
SWAPAB_AVAILABLE = fwd_ops is not None and hasattr(fwd_ops, "swapab_decode_supported")


def expect_swapab(seqlen_q, d, dv, nheads, nheads_kv, fa_version):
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
def record_swapab():
    """Record what each swapab_decode_supported call in _flash_attn_fwd returns.

    It is the last condition of the SwapAB branch, so True means the branch ran.
    The spy is read-only: the call under it is still the public flashmask_attention.
    Yields [] (nothing recorded) when the FlashMask build has no SwapAB decode kernel.
    """
    if not SWAPAB_AVAILABLE:
        yield []
        return
    real = fwd_ops.swapab_decode_supported
    taken = []

    def spy(*args, **kwargs):
        ok = real(*args, **kwargs)
        taken.append(bool(ok))
        return ok

    with mock.patch.object(fwd_ops, "swapab_decode_supported", spy):
        yield taken


# ---------------------------------------------------------------------------
# LSE reference (natural log) for the forward-only tests
# ---------------------------------------------------------------------------

def lse_ref(q, k, attn_bias, causal, upcast, sink=None):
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


def check_lse(
    lse, q_ref, k_ref, q_bf16, k_bf16, attn_bias, causal, rtol, sink=None, strict_sink=True
):
    """LSE within rtol * the naive low-precision error; -inf where every key is masked.

    With a sink the LSE includes it. strict_sink=False (main kernel) also accepts -inf
    for a row with every key masked: the main kernel skips a fully masked tile and never
    adds the sink there (its O is 0 either way). SwapAB must write LSE = sink.
    """
    lse_up, empty = lse_ref(q_ref, k_ref, attn_bias, causal, upcast=True, sink=sink)
    lse_naive, _ = lse_ref(q_bf16, k_bf16, attn_bias, causal, upcast=False, sink=sink)
    assert list(lse.shape) == list(lse_up.shape), f"lse shape {lse.shape} != {lse_up.shape}"
    # NaN also flags an LSE entry the kernel never wrote (poison_empty_buffers).
    assert not bool(paddle.isnan(lse).any().item()), "flashmask lse has NaN"
    assert bool((lse.masked_select(empty) == float("-inf")).all().item()), (
        "flashmask lse is not -inf for a fully masked row"
    )
    keep = ~empty
    if sink is not None and not strict_sink:
        _, keys_empty = lse_ref(q_ref, k_ref, attn_bias, causal, upcast=True)
        keep = keep & ~(keys_empty & (lse == float("-inf")))
    if bool(keep.any().item()):
        err = (lse - lse_up).abs().masked_select(keep).max().item()
        naive_err = (lse_naive - lse_up).abs().masked_select(keep).max().item()
        print(f"flashmask LSE max diff: {err}, naive low-precision: {naive_err}")
        assert err <= rtol * naive_err + 1e-3, f"lse max diff {err} > {rtol} * {naive_err} + 1e-3"
