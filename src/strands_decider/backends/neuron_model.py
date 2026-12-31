"""Gemma 4's text decoder on Trainium2 through TorchNeuron, one tensor-parallel rank per process.

`neuron.py` (the backend) starts one worker process per rank. Each loads its shard of the
checkpoint's text decoder straight from the safetensors files and runs every request as one
packed pass: the state's tokens, then each question's, under prefix_bidir. The state's queries
attend to the state's keys; each question's queries attend to the state's keys and to its own
question's keys, never another question's. The state never attends to a question, so packing
every question after one copy of the state gives each question the result it would get alone.

Every pass is padded into a bucket, so the graphs compile once per bucket: one bucket of tokens
for the state and the questions together (joint packing), or for a long state a state bucket and
a question bucket (the split pass). A joint bucket's decoder runs as graphs of `layers_per_graph`
layers, a split one's as one graph per layer type, called once per layer with its weights.

Gemma 4 E2B adds per-layer input embeddings and KV-shared layers: from the first shared layer
on, each layer reuses the keys and values of the last earlier layer of its type, so those layers
run on the read rows only (one per question), in a graph of their own.

The arithmetic follows transformers' Gemma 4 (modeling_gemma4.py) in bf16, as the reference
runs on CUDA: RMSNorm in float32, attention probabilities in float32, the residual stream in
bf16. The attention scores are computed from float32 copies of q and k.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np

PREFIX = "model.language_model."
STATE = -2  # joint packing's qid of a state token
VISION_LAYER_NAMES = (
    "ln_in",
    "w_q",
    "w_k",
    "w_v",
    "w_o",
    "q_norm",
    "k_norm",
    "ln_post_attn",
    "ln_pre_ff",
    "w_gate",
    "w_up",
    "w_down",
    "ln_post_ff",
)
NEG = -1.0e9  # an additive mask value: finite, so a fully masked padding row can't make a NaN


@dataclass(frozen=True)
class LayerShape:
    """One layer type's attention, as one rank holds it."""

    head_dim: int
    heads: int  # query heads, all ranks
    kv_heads: int  # key/value heads, all ranks
    k_eq_v: bool
    q_lo: int  # this rank's query heads [q_lo, q_lo + q_local)
    q_local: int
    kv_lo: int  # this rank's key/value heads [kv_lo, kv_lo + kv_local)
    kv_local: int

    @property
    def group(self) -> int:  # query heads per key/value head on this rank
        return self.q_local // self.kv_local


def layer_shape(text: Any, layer_type: str, world: int, rank: int) -> LayerShape:
    full = layer_type == "full_attention"
    # transformers 5.2x resolves a layer's head_dim and kv heads through per_layer_config.
    layer = text.per_layer_config[list(text.layer_types).index(layer_type)]
    head_dim = int(layer.head_dim)
    kv_heads = int(layer.num_key_value_heads)
    heads = text.num_attention_heads
    if world > heads and world % heads == 0:
        # More ranks than query heads (for a mixture of experts): each head on world / heads
        # ranks, which compute the same attention; o_proj is scaled by heads / world at load.
        q_local, q_lo = 1, rank % heads
    elif heads % world:
        raise ValueError(f"{heads} query heads don't split over {world} ranks")
    else:
        q_local = heads // world
        q_lo = rank * q_local
    group = heads // kv_heads
    kv_lo = q_lo // group
    kv_hi = (q_lo + q_local - 1) // group + 1
    shape = LayerShape(
        head_dim=head_dim,
        heads=heads,
        kv_heads=kv_heads,
        k_eq_v=bool(full and text.attention_k_eq_v),
        q_lo=q_lo,
        q_local=q_local,
        kv_lo=kv_lo,
        kv_local=kv_hi - kv_lo,
    )
    if shape.q_local % shape.kv_local:
        raise ValueError(f"rank {rank}: {q_local} query heads over {shape.kv_local} kv heads")
    return shape


# ------------------------------------------------------------------------------- the math


def _rms(x: Any, w: Any | None, eps: float) -> Any:
    """Gemma4RMSNorm: in float32, times the weight (no 1 + w), back to x's dtype."""
    import torch

    xf = x.float()
    y = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


def _rope(x: Any, cos: Any, sin: Any) -> Any:
    """x [T, heads, hd] with cos, sin [T, hd], in x's dtype as transformers applies them."""
    import torch

    cos, sin = cos[:, None, :], sin[:, None, :]
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def _attend(q: Any, k: Any, v: Any, bias: Any) -> Any:
    """softmax(q k^T + bias) v for q [kv, n, hd] over k, v [kv, m, hd] and bias [n or 1, m]:
    scores and probabilities in float32, the probabilities cast to v's dtype for the product."""
    import torch

    s = torch.matmul(q.float(), k.float().transpose(-1, -2))
    p = torch.softmax(s + bias, dim=-1).to(v.dtype)
    return torch.matmul(p, v)


def _identity(x: Any) -> Any:
    return x


def host_threads(n: int) -> None:
    """Sets this process's torch threads to `n`, after one call into MKL's vector math library
    (VML) on a single thread. VML sets itself up on its first call; when that call runs on
    several OpenMP threads, about 1 process in 100 at 4 threads (1 in 10 at 12; torch 2.14, MKL
    2024.2) computes one thread's chunk at VML's reduced accuracy. A rank's first VML call is its
    rope tables' cos: that chunk's values then round to a neighbouring bf16 at ~1.5 % of its
    elements, and every pass of that backend gives different rows.

    This is pytorch/pytorch#188792, a race in oneMKL's first-call kernel dispatch (the MKL side is
    analysed in pytorch/pytorch#209450). torch 2.16 makes that first call on one thread itself
    (pytorch/pytorch#207512). The Neuron SDK's torch 2.14 doesn't, so the call here stays until
    the SDK ships torch 2.16 or later."""
    import torch

    torch.set_num_threads(1)
    torch.ones(8).cos()
    torch.set_num_threads(n)


def nki_joint_choice(on: bool, lnc: int, tiles: int, opts: dict[str, Any]) -> tuple[bool, int]:
    """Whether a rank takes NKI joint attention, and from how many tokens: `on` (asked for, and
    the rank can run it), the rank's LNC and query-tile split (`tiles` > 1: its heads don't divide
    over the physical cores), and the options' thresholds. The order: nki_joint_min (default 2,048
    tokens at LNC=1, 3,072 at LNC=2); then a checkpoint's own threshold for the tile split
    (nki_joint_min_tile_split, neuron.NKI_JOINT_MIN_TILE_SPLIT); then its own threshold at this
    LNC (nki_joint_min_by_lnc, neuron.NKI_JOINT_MIN_BY_LNC), where 0 turns the kernel off."""
    threshold = int(opts.get("nki_joint_min", 2048 if lnc == 1 else 3072))
    if tiles > 1 and "nki_joint_min_tile_split" in opts:
        threshold = int(opts["nki_joint_min_tile_split"])
    by_lnc = opts.get("nki_joint_min_by_lnc") or {}
    if lnc in by_lnc:
        threshold = int(by_lnc[lnc])
        if threshold == 0:
            on = False
    return on, threshold


def _lnc() -> int:
    from .neuron_moe_nki import lnc

    return lnc()


_NKI_ATTN: list[Any] = []
_NKI_MLP: list[Any] = []


def _nki_mlp() -> Any:
    """nkilib's MLP kernel (gate and up projections, GELU-tanh, down projection) wrapped for torch."""
    if not _NKI_MLP:
        from nkilib.core.mlp.mlp import mlp
        from torch_neuronx.nki_hop import wrap_nki

        _NKI_MLP.append(wrap_nki(mlp))
    return _NKI_MLP[0]


def _nki_attention() -> Any:
    """nkilib's attention_cte wrapped for torch (as torch-neuronx's own SDPA decomposition
    wraps it), launched over the physical cores of the logical NeuronCore (2 at LNC=2)."""
    if not _NKI_ATTN:
        from nkilib.core.attention.attention_cte import attention_cte
        from torch_neuronx.nki_hop import wrap_nki

        _NKI_ATTN.append(wrap_nki(attention_cte))
    return _NKI_ATTN[0]


def decoder_layer(
    h: Any,
    w_qkv: Any,
    w_o: Any,
    w_gu: Any,
    w_down: Any,
    ln_in: Any,
    ln_post_attn: Any,
    ln_pre_ff: Any,
    ln_post_ff: Any,
    q_norm: Any,
    k_norm: Any,
    scalar: Any,
    w_pg: Any,
    w_pp: Any,
    ln_ple: Any,
    cos: Any,
    sin: Any,
    state_valid: Any,
    qid: Any,
    attn_rows: Any,
    attn_tiles: Any,
    attn_state: Any,
    ple: Any = None,
    *moe_w: Any,
    shape: LayerShape,
    state_len: int,
    eps: float,
    reduce: Any,
    q_chunk: int = 0,
    gather: Any = None,
    nki_state: bool = False,
    top_k: int = 0,
    moe_routed_min: int = 0,
    return_kv: bool = False,
    mlp_kernel: bool = False,
    nki_joint: bool = False,
    state_keys: int = 0,
    q_split: int = 1,
    row_collectives: tuple[Any, Any, Any] | None = None,
    moe_kw: dict[str, Any] | None = None,
) -> Any:
    """One Gemma4TextDecoderLayer over a packed prompt h [T, D] (T = state bucket + question
    bucket), on one rank's heads and MLP columns, the projection weights stored [in, out];
    `reduce` sums the row-parallel outputs.
    With `q_split` > 1 (the joint pass without nki_joint, sequence parallelism, q_split ranks per
    query head), the ranks of a head split its tokens into q_split blocks instead of each
    computing the same attention over all of them: this rank projects and attends only its
    block's rows, attn_rows [T / q_split] (int64), over every row's keys. `row_collectives` holds
    an all-gather and a reduce-scatter over the ranks of the row block (one per head) and an
    all-gather over the ranks of this rank's head (one per block, in block order): the normed
    input is gathered over the block, the keys and values over the head, and o_proj is
    reduce-scattered over the block back to the rank's token slice. `moe_kw`: _ffn_moe's
    gather_once / primary / split_min.
    With `gather` (sequence parallelism), h is this rank's slice of the tokens [T / ranks, D],
    `gather` all-gathers the normed input before each projection, and `reduce` is a
    reduce-scatter back to the slice: the norms and residual adds run on 1/ranks of the tokens.
    With per-layer inputs (w_pg, w_pp, ln_ple and this layer's `ple` [T, 256]) the layer ends
    with Gemma 4's per-layer-input block. With `return_kv` it also returns its keys and values
    [kv, T, hd], for the KV-shared layers. With `nki_joint`, the question rows' attention (every
    row's, in the joint pass) runs in neuron_attn_nki under the tables attn_rows / attn_tiles /
    attn_state of batch_tables; in the joint pass, `state_keys` > 0 bounds attention_cte to the
    first state_keys keys (every request's state lies there: neuron.pack_many's states_first).
    In the joint pass, state_valid is each token's request [T] (neuron.pack_many: several
    requests in one pass; request r's state tokens have qid STATE - r), and a token sees its own
    request's state only; one request is the case where every token's is STATE. In the split
    pass it marks the state bucket's real tokens [Sb]."""
    import torch

    sb = state_len
    hd, ql, kvl, g = shape.head_dim, shape.q_local, shape.kv_local, shape.group

    x = _rms(h, ln_in, eps)
    by_rows = sb == 0 and q_split > 1 and not nki_joint and row_collectives is not None
    if by_rows:
        assert row_collectives is not None
        gather_rows, reduce_rows, gather_heads = row_collectives
        # The row block's tokens [T / q_split, D] only: their queries, keys and values.
        cos, sin = torch.index_select(cos, 0, attn_rows), torch.index_select(sin, 0, attn_rows)
        qkv = torch.matmul(gather_rows(x), w_qkv)
    else:
        qkv = torch.matmul(x if gather is None else gather(x), w_qkv)
    t = qkv.shape[0]
    q = qkv[:, : ql * hd].reshape(t, ql, hd)
    k = qkv[:, ql * hd : (ql + kvl) * hd].reshape(t, kvl, hd)
    v = k if shape.k_eq_v else qkv[:, (ql + kvl) * hd :].reshape(t, kvl, hd)
    q = _rope(_rms(q, q_norm, eps), cos, sin)
    k = _rope(_rms(k, k_norm, eps), cos, sin)
    v = _rms(v, None, eps)
    tq = t
    if by_rows:  # every row's keys and values, from the head's other ranks
        kv = gather_heads(torch.cat([k, v], dim=-1).reshape(tq, 2 * kvl * hd))
        k, v = kv.reshape(-1, kvl, 2 * hd).split(hd, dim=-1)
        t = k.shape[0]
    q_rows, k_rows, v_rows = q, k, v  # [T, heads, hd]

    # [kv, group * T, hd]: the query heads of one kv head side by side, no repeated keys.
    q = q.permute(1, 0, 2).reshape(kvl, g, tq, hd)
    k = k.permute(1, 0, 2)
    v = v.permute(1, 0, 2)

    zero = torch.zeros((), dtype=torch.float32, device=h.device)
    neg = torch.full((), NEG, dtype=torch.float32, device=h.device)
    o_reduce = None
    if by_rows:
        # This rank's block of query rows (attn_rows) over every key; the head's other ranks take
        # the other blocks. o_proj then sums one copy of each head over the ranks of the block
        # instead of q_split copies scaled by 1 / q_split over all ranks: w_o's power-of-two
        # scale is undone, exactly.
        n, row_ids = tq, attn_rows
        qr, sr = torch.index_select(qid, 0, row_ids), torch.index_select(state_valid, 0, row_ids)
        own = sr[:, None] == state_valid[None, :]
        allowed = ((qid[None, :] <= STATE) & own) | (
            (qr[:, None] == qid[None, :]) & (qid[None, :] >= 0)
        )
        bias = torch.where(allowed, zero, neg)  # [T / q_split, T]
        chunk = q_chunk if q_chunk and q_chunk < n else n
        outs = []
        for c in range(0, n, chunk):
            m = min(chunk, n - c)
            qc = q[:, :, c : c + m].reshape(kvl, g * m, hd)
            bc = bias[None, c : c + m].expand(g, -1, -1).reshape(g * m, t)
            outs.append(_attend(qc, k, v, bc).reshape(kvl, g, m, hd))
        attn = torch.cat(outs, dim=2).reshape(ql, n, hd).permute(1, 0, 2).reshape(n, ql * hd)

        def o_reduce(y: Any) -> Any:
            return reduce_rows(y * q_split)

    elif sb == 0 and nki_joint:
        # The same attention in one NKI pass that skips the masked key tiles (neuron_attn_nki).
        from .neuron_attn_nki import strands_attention

        attn = strands_attention(
            q_rows, k_rows, v_rows, attn_rows, attn_tiles, attn_state, state_keys=state_keys
        )
    elif sb == 0:
        # Joint packing: one bucket of T tokens, the state first (qid STATE), then each
        # question (qid i), then padding (-1). A token sees the state's tokens; a question's
        # token also sees its own question's. The state's tokens see only the state. Several
        # requests: request r's state (qid STATE - r) and questions follow request r - 1's,
        # and a token sees only its own request's state (state_valid: each token's request).
        own = state_valid[:, None] == state_valid[None, :]
        allowed = ((qid[None, :] <= STATE) & own) | (
            (qid[:, None] == qid[None, :]) & (qid[None, :] >= 0)
        )
        bias = torch.where(allowed, zero, neg)  # [T, T]
        chunk = q_chunk if q_chunk and q_chunk < t else t
        outs = []
        for c in range(0, t, chunk):
            n = min(chunk, t - c)
            qc = q[:, :, c : c + n].reshape(kvl, g * n, hd)
            bc = bias[None, c : c + n].expand(g, -1, -1).reshape(g * n, t)
            outs.append(_attend(qc, k, v, bc).reshape(kvl, g, n, hd))
        attn = torch.cat(outs, dim=2).reshape(ql, t, hd).permute(1, 0, 2).reshape(t, ql * hd)
    if sb == 0:
        h = _mlp_half(
            h,
            attn,
            w_o,
            w_gu,
            w_down,
            ln_post_attn,
            ln_pre_ff,
            ln_post_ff,
            scalar,
            eps,
            reduce,
            gather,
            (w_pg, w_pp, ln_ple, ple),
            mlp_kernel,
            moe_w,
            top_k,
            moe_routed_min,
            o_reduce,
            moe_kw,
        )
        return (h, k, v) if return_kv else h
    state_bias = torch.where(state_valid, zero, neg)[None, :]  # [1, Sb]
    ks, vs = k[:, :sb], v[:, :sb]
    outs = []
    if nki_state:
        # The state's queries over the state's real keys with the NKI Library's flash kernel
        # (attention_cte, non-causal, each query's keys bounded to [0, len(state))): no
        # [Sb, Sb] score matrix in HBM.
        n_q = kvl * g
        bmin = torch.zeros(n_q, sb, 1, dtype=torch.float32, device=h.device)
        bmax = state_valid.to(torch.float32).sum().reshape(1, 1, 1).expand(n_q, sb, 1).contiguous()
        o = _nki_attention()[(_lnc(),)](
            q[:, :, :sb].reshape(n_q, sb, hd).contiguous(),
            ks.contiguous(),
            vs.contiguous(),
            scale=1.0,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bmin,
            bound_max=bmax,
        )
        outs.append(o.reshape(kvl, g, sb, hd))
    else:
        chunk = q_chunk if q_chunk and q_chunk < sb else sb
        for c in range(0, sb, chunk):
            n = min(chunk, sb - c)  # the state's rows only: the last chunk may be shorter
            qs = q[:, :, c : c + n].reshape(kvl, g * n, hd)
            outs.append(_attend(qs, ks, vs, state_bias).reshape(kvl, g, -1, hd))
    pq = t - sb
    if nki_joint:
        from .neuron_attn_nki import strands_attention

        a_s = torch.cat(outs, dim=2).reshape(ql, sb, hd).permute(1, 0, 2).reshape(sb, ql * hd)
        a_q = strands_attention(
            q_rows, k_rows, v_rows, attn_rows, attn_tiles, attn_state, row_lo=sb, state_keys=sb
        )
        attn = torch.cat([a_s, a_q], dim=0)
    else:
        # The question's queries see the state's real tokens and their own question's tokens.
        same = (qid[:, None] == qid[None, :]) & (qid[None, :] >= 0)
        q_bias = torch.cat(
            [state_bias.expand(qid.shape[0], sb), torch.where(same, zero, neg)], dim=1
        )  # [Pb, T]
        chunk = q_chunk if q_chunk and q_chunk < pq else pq
        # At most ~128M elements in one chunk's [heads x rows, T] float32 scores: 3,072 question
        # tokens over a 24,576-token state with 8 heads per rank would need 2.7 GB in one chunk.
        chunk = max(128, min(chunk, (128 << 20) // max(1, ql * t) // 128 * 128))
        for c in range(0, pq, chunk):
            n = min(chunk, pq - c)
            qp = q[:, :, sb + c : sb + c + n].reshape(kvl, g * n, hd)
            qb = q_bias[None, c : c + n].expand(g, -1, -1).reshape(g * n, t)
            outs.append(_attend(qp, k, v, qb).reshape(kvl, g, n, hd))
        attn = torch.cat(outs, dim=2).reshape(ql, t, hd).permute(1, 0, 2).reshape(t, ql * hd)
    h = _mlp_half(
        h,
        attn,
        w_o,
        w_gu,
        w_down,
        ln_post_attn,
        ln_pre_ff,
        ln_post_ff,
        scalar,
        eps,
        reduce,
        gather,
        (w_pg, w_pp, ln_ple, ple),
        mlp_kernel,
        moe_w,
        top_k,
        moe_routed_min,
        None,
        moe_kw,
    )
    return (h, k, v) if return_kv else h


def _per_layer_input(h: Any, w_pg: Any, w_pp: Any, ln_ple: Any, ple: Any, eps: float) -> Any:
    """Gemma4TextDecoderLayer's per-layer-input block: h + norm(proj(gelu(gate(h)) * ple)).
    Its weights are whole on every rank, so it needs no collective."""
    import torch

    g = torch.nn.functional.gelu(torch.matmul(h, w_pg), approximate="tanh") * ple
    return h + _rms(torch.matmul(g, w_pp), ln_ple, eps)


def _mlp_half(
    h: Any,
    attn: Any,
    w_o: Any,
    w_gu: Any,
    w_down: Any,
    ln_post_attn: Any,
    ln_pre_ff: Any,
    ln_post_ff: Any,
    scalar: Any,
    eps: float,
    reduce: Any,
    gather: Any = None,
    ple: tuple[Any, Any, Any, Any] | None = None,
    mlp_kernel: bool = False,
    moe_w: tuple[Any, ...] = (),
    top_k: int = 0,
    moe_routed_min: int = 0,
    o_reduce: Any = None,
    moe_kw: dict[str, Any] | None = None,
) -> Any:
    """The rest of the layer after attention: o_proj, the residual, the MLP (with the experts
    beside it when the layer has them), the per-layer input (when `ple` holds its weights and
    input), the layer scalar. With `mlp_kernel`, w_gu is [2, in, out] (gate, up) and nkilib's
    MLP kernel runs the MLP. `o_reduce` (default `reduce`) sums o_proj's outputs."""
    import torch

    h = h + _rms((o_reduce or reduce)(torch.matmul(attn, w_o)), ln_post_attn, eps)
    if moe_w:
        h = h + _ffn_moe(
            h,
            w_gu,
            w_down,
            ln_pre_ff,
            ln_post_ff,
            moe_w,
            eps,
            reduce,
            gather,
            top_k,
            moe_routed_min,
            **(moe_kw or {}),
        )
        return h * scalar
    x = _rms(h, ln_pre_ff, eps)
    xg = x if gather is None else gather(x)
    if mlp_kernel:
        from nkilib.core.utils.common_types import ActFnType, NormType

        out = _nki_mlp()[(_lnc(),)](
            xg[None],
            w_gu[0],
            w_gu[1],
            w_down,
            activation_fn=ActFnType.GELU_Tanh_Approx,
            normalization_type=NormType.NO_NORM,
            force_cte_mode=True,
        )
        m = (out[0] if isinstance(out, (list, tuple)) else out).reshape(xg.shape[0], -1)
        h = h + _rms(reduce(m), ln_post_ff, eps)
        return (h if ple is None or ple[0] is None else _per_layer_input(h, *ple, eps)) * scalar
    if w_gu.dim() == 3:  # stored for the kernel, on a bucket below its threshold
        m = torch.nn.functional.gelu(torch.matmul(xg, w_gu[0]), approximate="tanh") * torch.matmul(
            xg, w_gu[1]
        )
    else:
        gu = torch.matmul(xg, w_gu)
        inter = gu.shape[-1] // 2
        m = torch.nn.functional.gelu(gu[:, :inter], approximate="tanh") * gu[:, inter:]
    h = h + _rms(reduce(torch.matmul(m, w_down)), ln_post_ff, eps)
    if ple is not None and ple[0] is not None:
        w_pg, w_pp, ln_ple, inp = ple
        h = _per_layer_input(h, w_pg, w_pp, ln_ple, inp, eps)
    return h * scalar


def _ffn_moe(
    h: Any,
    w_gu: Any,
    w_down: Any,
    ln_pre_ff: Any,
    ln_post_ff: Any,
    moe_w: tuple[Any, ...],
    eps: float,
    reduce: Any,
    gather: Any,
    top_k: int,
    routed_min: int = 0,
    gather_once: bool = False,
    primary: int = 0,
    split_min: int = 0,
) -> Any:
    """Gemma 4's feed-forward with a mixture of experts (enable_moe_block), as
    Gemma4TextDecoderLayer runs it: the dense MLP on pre_feedforward_layernorm(h) and, beside it,
    the experts on pre_feedforward_layernorm_2(h), routed from h itself; each branch normed
    (post_feedforward_layernorm_1 / _2), summed, then post_feedforward_layernorm.

    The dense MLP's columns and the experts are split over the ranks. Each rank routes its own
    tokens; their top-k weights and expert ids are gathered with the normed inputs, and each rank
    runs its experts on every token, weighted by the token's weight for that expert (0 when it
    isn't among the token's top k): exact, with static shapes. The local experts run as two
    matmuls: e_gu [D, n, 2I] for all of them, then each expert's activation times its weights
    and one down projection, e_down [n, I, D], that sums them. From `routed_min` tokens (on a
    NeuronCore), each local expert runs on its routed tokens only instead (neuron_moe_nki): the
    same sum without the rows whose weight is 0. One reduce(-scatter) sums both branches' outputs
    over the ranks. With `gather_once`, ln_pre_ff and ln_pre_ff_2 are already in w_gu's and
    e_gu's rows and one normed copy of the rows is gathered. With split experts
    (e_ids [3, n]), passes of fewer than `split_min` tokens run the first `primary` slots only,
    each on all its expert's tokens."""
    import torch

    (r_proj, r_scale, r_pes, e_gu, e_down, ln_post_ff_1, ln_post_ff_2, ln_pre_ff_2, e_ids) = moe_w
    d = h.shape[-1]
    # Gemma4TextRouter, in float32 (transformers rounds the logits to bf16 first; a top-k near-tie
    # between bf16 logits turns over with the summation order).
    r = _rms(h.float(), None, eps) * r_scale.float() * (d**-0.5)
    probs = torch.softmax(torch.matmul(r, r_proj.float()), dim=-1)
    top_w, top_i = torch.topk(probs, k=top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    onehot = (top_i[..., None] == torch.arange(r_proj.shape[1], device=h.device)).to(torch.float32)
    top_w = top_w * torch.matmul(onehot, r_pes.float())  # per_expert_scale[top_i]
    # Expert ids in float32 are exact; e_ids (this rank's experts) is a tensor, not a constant,
    # so every rank runs the same compiled graph.
    route = torch.cat([top_w, top_i.to(torch.float32)], dim=-1)
    k = top_k
    if gather_once:
        # The pre-feed-forward norms' weights are folded into w_gu's and e_gu's rows (Rank), so
        # both branches take the same normed rows: one copy [T, D] is gathered instead of two.
        # (The routes stay a gather of their own: gathered as columns of the same rows, the
        # slices out of the gathered rows cost more than a second gather.)
        x1 = _rms(h, None, eps)
        if gather is not None:
            x1, route = gather(x1), gather(route)
        x2 = x1
        r_w, r_i = route[:, :k], route[:, k:]
    else:
        x = torch.cat([_rms(h, ln_pre_ff, eps), _rms(h, ln_pre_ff_2, eps)], dim=-1)
        if gather is not None:
            x, route = gather(x), gather(route)
        x1, x2 = x[:, :d], x[:, d:]
        r_w, r_i = route[:, :k], route[:, k:]
    t = x2.shape[0]
    n = e_gu.shape[1]
    # Split experts ([3, n] slots, expert_slots) on a pass shorter than split_min: each rank's
    # first `primary` slots hold part 0 of distinct experts, every expert once over the ranks,
    # so these run whole (on all their tokens) and the other parts' slots are skipped.
    whole = e_ids.dim() == 2 and 0 < primary < n and t < split_min
    w_e_gu, w_e_down = e_gu, e_down
    if whole:
        n = primary
        hit = (r_i[:, :, None] == e_ids[0][None, None, :primary]).to(torch.float32)
        comb = (hit * r_w[:, :, None]).sum(1)  # [T, primary slots]
        e_gu, e_down = e_gu[:, :primary], e_down[:primary]
    elif e_ids.dim() == 2:
        # [3, n]: each slot's expert, part and number of parts (expert_slots): a part takes the
        # tokens whose index % parts is its part
        t_ix = torch.arange(t, device=h.device, dtype=torch.float32)[:, None]
        mine = (torch.remainder(t_ix, e_ids[2][None, :]) == e_ids[1][None, :]).to(torch.float32)
        hit = (r_i[:, :, None] == e_ids[0][None, None, :]).to(torch.float32)
        comb = (hit * r_w[:, :, None]).sum(1) * mine  # [T, local slots]
    else:
        hit = (r_i[:, :, None] == e_ids[None, None, :]).to(torch.float32)
        comb = (hit * r_w[:, :, None]).sum(1)  # [T, local experts]

    gu = torch.matmul(x1, w_gu)
    inter = gu.shape[-1] // 2
    m1 = torch.matmul(
        torch.nn.functional.gelu(gu[:, :inter], approximate="tanh") * gu[:, inter:], w_down
    )
    i2 = e_gu.shape[2]
    if routed_min and t >= routed_min:
        from .neuron_moe_nki import routed_experts

        # with `whole`, the kernel runs the first `primary` slots of the whole weights (comb's)
        y = routed_experts(x2, comb, w_e_gu, w_e_down).to(h.dtype)
    else:
        if whole:  # the primary slots, read in place (no copy of a slice of e_gu)
            g = torch.einsum("td,dni->tni", x2, e_gu)
        else:
            g = torch.matmul(x2, e_gu.reshape(d, n * i2)).reshape(t, n, i2)
        a = torch.nn.functional.gelu(g[..., : i2 // 2], approximate="tanh") * g[..., i2 // 2 :]
        a = (a * comb[:, :, None]).to(h.dtype).reshape(t, n * i2 // 2)
        y = torch.matmul(a, e_down.reshape(n * i2 // 2, d))
    out = reduce(torch.cat([m1, y], dim=-1))
    m = _rms(out[:, :d], ln_post_ff_1, eps) + _rms(out[:, d:], ln_post_ff_2, eps)
    return _rms(m, ln_post_ff, eps)


WEIGHT_NAMES = (
    "w_qkv",
    "w_o",
    "w_gu",
    "w_down",
    "ln_in",
    "ln_post_attn",
    "ln_pre_ff",
    "ln_post_ff",
    "q_norm",
    "k_norm",
    "scalar",
    "w_pg",
    "w_pp",
    "ln_ple",
)
# A KV-shared layer has no keys or values of its own.
SHARED_NAMES = tuple(n for n in WEIGHT_NAMES if n != "k_norm")
# A mixture-of-experts layer's further weights, passed after the layer's other inputs.
MOE_NAMES = (
    "r_proj",
    "r_scale",
    "r_pes",
    "e_gu",
    "e_down",
    "ln_post_ff_1",
    "ln_post_ff_2",
    "ln_pre_ff_2",
    "e_ids",
)


def decoder_block(
    h: Any,
    cos_s: Any,
    sin_s: Any,
    cos_f: Any,
    sin_f: Any,
    state_valid: Any,
    qid: Any,
    attn_rows: Any,
    attn_tiles: Any,
    attn_state: Any,
    *weights: Any,
    shapes: tuple[LayerShape, ...],
    full: tuple[bool, ...],
    n_ple: int = 0,
    return_kv: bool = False,
    **kw: Any,
) -> Any:
    """Consecutive decoder layers in one graph; `weights` holds each layer's WEIGHT_NAMES (and
    MOE_NAMES for a mixture of experts), then (with per-layer inputs) each layer's input
    [T, 256]. With `return_kv`: h, then the keys and values of the block's last sliding layer
    and of its last full layer, if it has one."""
    n = len(WEIGHT_NAMES)
    m = n + (len(MOE_NAMES) if kw.get("top_k") else 0)
    ples = weights[len(shapes) * m :] if n_ple else ()
    kv: dict[bool, Any] = {}
    for i, shape in enumerate(shapes):
        c, s = (cos_f, sin_f) if full[i] else (cos_s, sin_s)
        w = weights[i * m : (i + 1) * m]
        args = (*w[:n], c, s, state_valid, qid, attn_rows, attn_tiles, attn_state)
        args = (*args, ples[i] if ples else None, *w[n:])
        out = decoder_layer(h, *args, shape=shape, return_kv=return_kv, **kw)
        if return_kv:
            h, k, v = out
            kv[full[i]] = (k, v)
        else:
            h = out
    if not return_kv:
        return h
    return (h, *[x for f in (False, True) if f in kv for x in kv[f]])


def shared_block(
    h: Any,
    bias: Any,
    cos_s: Any,
    sin_s: Any,
    cos_f: Any,
    sin_f: Any,
    k_s: Any,
    v_s: Any,
    k_f: Any,
    v_f: Any,
    *weights: Any,
    shapes: tuple[LayerShape, ...],
    full: tuple[bool, ...],
    eps: float,
    reduce: Any,
) -> Any:
    """KV-shared decoder layers on the read rows h [R, D]. Their keys and values [kv, T, hd]
    are the last non-shared layer's of the same type (k_s/v_s sliding, k_f/v_f full), so no
    other token's hidden state is needed; `bias` [R, T] is each row's prefix_bidir mask.
    `weights` holds each layer's SHARED_NAMES, then each layer's per-layer input rows [R, 256].
    `reduce` sums the row-parallel outputs (an all-reduce)."""
    import torch

    n = len(SHARED_NAMES)
    ples = weights[len(shapes) * n :]
    for i, shape in enumerate(shapes):
        (w_q, w_o, w_gu, w_down, ln_in, ln_post_attn, ln_pre_ff, ln_post_ff, q_norm, scalar) = (
            weights[i * n : i * n + 10]
        )
        w_pg, w_pp, ln_ple = weights[i * n + 10 : (i + 1) * n]
        c, s = (cos_f, sin_f) if full[i] else (cos_s, sin_s)
        k, v = (k_f, v_f) if full[i] else (k_s, v_s)
        hd, ql, kvl, g = shape.head_dim, shape.q_local, shape.kv_local, shape.group
        r = h.shape[0]
        q = torch.matmul(_rms(h, ln_in, eps), w_q).reshape(r, ql, hd)
        q = _rope(_rms(q, q_norm, eps), c, s).permute(1, 0, 2).reshape(kvl, g * r, hd)
        b = bias[None].expand(g, -1, -1).reshape(g * r, -1)
        attn = _attend(q, k, v, b).reshape(ql, r, hd).permute(1, 0, 2).reshape(r, ql * hd)
        h = _mlp_half(
            h,
            attn,
            w_o,
            w_gu,
            w_down,
            ln_post_attn,
            ln_pre_ff,
            ln_post_ff,
            scalar,
            eps,
            reduce,
            None,
            (w_pg, w_pp, ln_ple, ples[i]),
        )
    return h


def rows_of(
    h: Any,
    positions: Any,
    qid: Any,
    state_valid: Any,
    rows: Any,
    cos_s: Any,
    sin_s: Any,
    cos_f: Any,
    sin_f: Any,
    *,
    state_len: int,
    gather: Any = None,
) -> tuple[Any, ...]:
    """Into the KV-shared layers: h at the read rows [R, D] (gathered first under sequence
    parallelism), their cos and sin, and each row's mask over the T keys [R, T]: its own
    request's state's real tokens and its own question's. In the joint pass state_valid is each
    token's request (neuron.pack_many: request r's state tokens have qid STATE - r)."""
    import torch

    if gather is not None:
        h = gather(h)
    if state_len:  # the split pass: the state's slots, then the questions' (qid)
        one = torch.ones_like(qid[:1])
        kq = torch.cat([torch.where(state_valid, one * STATE, one * -1), qid])
        rq = torch.index_select(kq, 0, rows)
        allowed = (kq[None, :] == STATE) | ((kq[None, :] == rq[:, None]) & (kq[None, :] >= 0))
    else:
        rq = torch.index_select(qid, 0, rows)
        rs = torch.index_select(state_valid, 0, rows)
        own = state_valid[None, :] == rs[:, None]
        allowed = ((qid[None, :] <= STATE) & own) | (
            (qid[None, :] == rq[:, None]) & (qid[None, :] >= 0)
        )
    zero = torch.zeros((), dtype=torch.float32, device=h.device)
    neg = torch.full((), NEG, dtype=torch.float32, device=h.device)
    p = torch.index_select(positions, 0, rows)
    return (
        torch.index_select(h, 0, rows),
        torch.where(allowed, zero, neg),
        torch.index_select(cos_s, 0, p),
        torch.index_select(sin_s, 0, p),
        torch.index_select(cos_f, 0, p),
        torch.index_select(sin_f, 0, p),
    )


def embed(
    ids: Any,
    positions: Any,
    table: Any,
    scale: Any,
    cos_s: Any,
    sin_s: Any,
    cos_f: Any,
    sin_f: Any,
    ple: tuple[Any, ...] | None = None,
    img: Any = None,
    where: Any = None,
    *,
    vocab_lo: int,
    reduce: Any,
    allreduce: Any = None,
    ple_layers: tuple[int, int] = (0, 0),
    ple_dim: int = 0,
    eps: float = 1e-6,
    world: int = 1,
    rank: int = 0,
) -> tuple[Any, ...]:
    """The scaled token embeddings [T, D] from this rank's vocabulary rows (summed over ranks),
    and each layer type's cos and sin at `positions`. With per-layer inputs (`ple`: the table,
    its scale, the model projection [D, layers x 256], its norm, the rows read and this rank's
    token ids; whole on every rank), also each non-shared layer's inputs for this rank's tokens
    [T or T / ranks, 256], then each shared layer's at the rows [R, 256]: Gemma4TextModel's
    get_per_layer_inputs and project_per_layer_inputs. Under sequence parallelism the rows'
    embeddings are all-reduced from this rank's partial sums. With an image's soft tokens (`img`,
    `where`: splice's), they replace the placeholders' embeddings before the per-layer inputs'
    projection, as Gemma4TextModel projects the merged embeddings (the placeholders' ids are the
    pad token's then, as Gemma4Model's llm_input_ids)."""
    import torch

    local = ids - vocab_lo
    ok = (local >= 0) & (local < table.shape[0])
    part = torch.index_select(table, 0, torch.where(ok, local, torch.zeros_like(local)))
    part = part * ok[:, None].to(part.dtype)
    e = reduce(part) * scale
    if img is not None:
        e = splice(e, img, where, world=world, rank=rank)
    out = (
        e,
        torch.index_select(cos_s, 0, positions),
        torch.index_select(sin_s, 0, positions),
        torch.index_select(cos_f, 0, positions),
        torch.index_select(sin_f, 0, positions),
    )
    if ple is None:
        return out
    ple_table, ple_scale, ple_proj, ple_norm, rows, ids_local = ple
    n_ns, n_sh = ple_layers
    hidden = e.shape[-1]

    def per_layer(tok: Any, emb: Any, lo: int, n: int) -> list[Any]:
        cols = slice(lo * ple_dim, (lo + n) * ple_dim)
        t = torch.index_select(ple_table, 0, tok)[:, cols] * ple_scale
        # bf16 x a Python float is computed in float32 and rounded once, as on the reference.
        p = (torch.matmul(emb, ple_proj[:, cols]).float() * hidden**-0.5).to(emb.dtype)
        p = _rms(p.reshape(p.shape[0], n, ple_dim), ple_norm, eps)
        p = ((p + t.reshape(t.shape[0], n, ple_dim)).float() * 2.0**-0.5).to(emb.dtype)
        return [p[:, i].contiguous() for i in range(n)]

    ns = per_layer(ids if ids_local is None else ids_local, e, 0, n_ns) if n_ns else []
    if allreduce is not None:
        e_rows = allreduce(torch.index_select(part, 0, rows)) * scale
    else:
        e_rows = torch.index_select(e, 0, rows)
    sh = per_layer(torch.index_select(ids, 0, rows), e_rows, n_ns, n_sh) if n_sh else []
    return (*out, *ns, *sh)


def splice(h: Any, img: Any, where: Any, *, world: int, rank: int) -> Any:
    """The state's image placeholders' embeddings replaced by the image's soft tokens:
    h [T / world, D] this rank's slice of the embeddings (sequence parallelism), img [N, D] every
    image's soft tokens in prompt order, where [T] int32: each prompt token's soft-token row, -1
    for text. As Gemma4Model.forward's masked_scatter of the image features."""
    import torch

    n = h.shape[0]
    w = where[rank * n : (rank + 1) * n] if world > 1 else where
    rows = torch.index_select(img, 0, torch.clamp(w, min=0))
    return torch.where((w >= 0)[:, None], rows.to(h.dtype), h)


def final(
    h: Any, rows: Any, norm: Any, *, eps: float, gather: Any = None, at_rows: bool = False
) -> Any:
    """The final norm at the rows read, float32 [rows, D] (h gathered first under sequence
    parallelism; with `at_rows`, h is already those rows)."""
    import torch

    if at_rows:
        return _rms(h, norm, eps).float()
    if gather is not None:
        h = gather(h)
    return _rms(torch.index_select(h, 0, rows), norm, eps).float()


def _rotary_embedding(text: Any) -> Any:
    """transformers' rotary embedding for the text config: Gemma 4's, or the 12B's
    Gemma4Unified one."""
    if text.model_type == "gemma4_unified_text":
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedTextRotaryEmbedding,
        )

        return Gemma4UnifiedTextRotaryEmbedding(text)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    return Gemma4TextRotaryEmbedding(text)


# ------------------------------------------------------------------------------ the weights


class Shards:
    """Reads one rank's slices of the checkpoint's tensors through safetensors' lazy slices."""

    def __init__(self, path: str):
        from safetensors import safe_open

        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self.where = json.load(f)["weight_map"]
        else:  # a one-file checkpoint, such as the 12B
            with safe_open(os.path.join(path, "model.safetensors"), framework="pt") as f:
                self.where = dict.fromkeys(f.keys(), "model.safetensors")
        self.files = {
            name: safe_open(os.path.join(path, name), framework="pt")
            for name in sorted(set(self.where.values()))
        }

    def shape(self, key: str) -> list[int]:
        return list(self.files[self.where[PREFIX + key]].get_slice(PREFIX + key).get_shape())

    def has(self, key: str) -> bool:
        return PREFIX + key in self.where

    def has_full(self, name: str) -> bool:
        return name in self.where

    def get_full(self, name: str) -> Any:
        return self.files[self.where[name]].get_tensor(name)

    def get(
        self, key: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None
    ) -> Any:
        sl = self.files[self.where[PREFIX + key]].get_slice(PREFIX + key)
        if rows is not None and cols is not None:
            return sl[rows[0] : rows[1], cols[0] : cols[1]]
        if rows is not None:
            return sl[rows[0] : rows[1]]
        if cols is not None:
            return sl[:, cols[0] : cols[1]]
        return sl[:]

    def rows(self, key: str, ids: list[int]) -> Any:
        """Rows `ids` of the tensor, in that order (each run of consecutive ids read as one slice)."""
        import torch

        sl = self.files[self.where[PREFIX + key]].get_slice(PREFIX + key)
        parts, a = [], 0
        for b in range(1, len(ids) + 1):
            if b == len(ids) or ids[b] != ids[b - 1] + 1:
                parts.append(sl[ids[a] : ids[b - 1] + 1])
                a = b
        return torch.cat(parts) if len(parts) > 1 else parts[0]


def expert_placement(load: Any, layers: int, experts: int, world: int) -> list[list[list[int]]]:
    """Each layer's experts per rank, [layer][rank] -> sorted global ids, `experts / world` each.
    Without `load`, contiguous ranges (rank r: r * n .. (r + 1) * n - 1). With `load` [layers,
    experts] (each expert's share of a layer's routed tokens), greedy longest-processing-time:
    the experts in decreasing load, each to the least-loaded rank that has room, so every rank's
    routed tokens (and with them its experts' time before the reduce-scatter) come out close to
    even. Which rank holds an expert changes only which partial sum its tokens add to: the
    result is the same up to the order of the reduction's terms."""
    n = experts // world
    if load is None:
        return [[list(range(r * n, (r + 1) * n)) for r in range(world)] for _ in range(layers)]
    out = []
    for row in load:
        if len(row) != experts:
            raise ValueError(f"an expert load row has {len(row)} entries, not {experts}")
        # stable: ties keep id order, so every rank computes the same placement
        order = sorted(range(experts), key=lambda e: (-float(row[e]), e))
        total = [0.0] * world
        groups: list[list[int]] = [[] for _ in range(world)]
        for e in order:
            r = min((r for r in range(world) if len(groups[r]) < n), key=lambda r: (total[r], r))
            groups[r].append(e)
            total[r] += float(row[e])
        out.append([sorted(g) for g in groups])
    if len(out) != layers:
        raise ValueError(f"the expert load has {len(out)} layers, the model {layers}")
    return out


def expert_slots(
    load: Any, layers: int, experts: int, world: int, extra: int
) -> list[list[list[tuple[int, int, int]]]]:
    """Like expert_placement, with `extra` more expert slots per rank, each holding one part of a
    busy expert: [layer][rank] -> (expert, part, parts). An expert in `parts` parts runs part j
    on tokens t with t % parts == j. The parts go to the experts with the most load per part.
    A rank's first experts / world slots (its primaries, sorted) hold part 0 of distinct experts,
    every expert once over the ranks, placed heaviest part first on the least-loaded rank; then
    its `extra` slots (sorted) take the other parts the same way, on a rank without that expert
    where one has room. Every token still reaches each of its experts once, so the sum is the
    same up to the order of its terms; and the primaries alone, each on all its expert's tokens,
    give the same sum too (_ffn_moe's short passes)."""
    n = experts // world + extra
    if load is None or extra < 1:
        base = expert_placement(load, layers, experts, world)
        return [[[(e, 0, 1) for e in g] for g in lay] for lay in base]
    out = []
    for row in load:
        if len(row) != experts:
            raise ValueError(f"an expert load row has {len(row)} entries, not {experts}")
        w = [max(float(x), 0.0) for x in row]
        parts = [1] * experts
        for _ in range(world * n - experts):
            e = max(
                (e for e in range(experts) if parts[e] < world),
                key=lambda e: (w[e] / parts[e], -e),
            )
            parts[e] += 1
        n0 = experts // world
        total = [0.0] * world
        prim: list[list[tuple[int, int, int]]] = [[] for _ in range(world)]
        ext: list[list[tuple[int, int, int]]] = [[] for _ in range(world)]
        for e in sorted(range(experts), key=lambda e: (-w[e] / parts[e], e)):
            r = min((r for r in range(world) if len(prim[r]) < n0), key=lambda r: (total[r], r))
            prim[r].append((e, 0, parts[e]))
            total[r] += w[e] / parts[e]
        items = sorted(
            ((e, j) for e in range(experts) for j in range(1, parts[e])),
            key=lambda it: (-w[it[0]] / parts[it[0]], it[0], it[1]),
        )
        for e, j in items:
            room = [r for r in range(world) if len(ext[r]) < extra]
            free = [r for r in room if all(x[0] != e for x in prim[r] + ext[r])]
            r = min(free or room, key=lambda r: (total[r], r))
            ext[r].append((e, j, parts[e]))
            total[r] += w[e] / parts[e]
        out.append([sorted(prim[r]) + sorted(ext[r]) for r in range(world)])
    if len(out) != layers:
        raise ValueError(f"the expert load has {len(out)} layers, the model {layers}")
    return out


# ------------------------------------------------------------------------------- the rank


class Rank:
    """One tensor-parallel rank: its shard on its NeuronCore and the compiled graphs."""

    def __init__(self, path: str, world: int, rank: int, opts: dict[str, Any]):
        import torch
        import transformers

        self.world, self.rank, self.opts = world, rank, opts
        self.compiled = bool(opts.get("compile", True))
        self.q_chunk = int(opts.get("q_chunk", 4096))  # query rows per attention chunk
        config = transformers.AutoConfig.from_pretrained(path)
        text = config.get_text_config()
        self.text = text
        self.eps = float(text.rms_norm_eps)
        self.layer_types = list(text.layer_types)
        self.shapes = {t: layer_shape(text, t, world, rank) for t in sorted(set(self.layer_types))}
        n_layers = len(self.layer_types)
        # From layer first_shared on, layers reuse an earlier layer's keys and values (E2B: 15).
        self.first_shared = n_layers - int(getattr(text, "num_kv_shared_layers", 0) or 0)
        self.ple_dim = int(getattr(text, "hidden_size_per_layer_input", 0) or 0)
        # Layers per compiled graph in the joint buckets: the 31B's 5 sliding + 1 full, or with
        # KV-shared layers all the non-shared ones; the shared layers, on the rows, in their own.
        # A mixture of experts on fewer than 16 ranks takes 3: two graphs (sliding x 3; sliding x 2
        # + full) reused 5 times each. On the 26B-A4B on one trn2 device 6 is 7 % slower on
        # 30-question requests (LNC=2, 4 ranks; 5 % at LNC=1, 8 ranks) and 1 is 5 % slower on
        # one-question ones. From 16 ranks 6 is faster: at its default 1 x 64 (LNC=2), JevBench
        # 1 question +8 %, 30 questions +4 %, Typed Decisions at 8 clients +5 %; at 16 ranks
        # +2-4 % (docs/inference.md, STRANDS_NEURON_LAYERS_PER_GRAPH).
        moe = bool(getattr(text, "enable_moe_block", False))
        full = (6 if world >= 16 else 3) if moe else 6
        default = self.first_shared if self.first_shared < n_layers else full
        self.per_graph = int(opts.get("layers_per_graph", default))
        self.shared_per_graph = int(opts.get("shared_per_graph", n_layers - self.first_shared))
        if self.first_shared < n_layers and self.first_shared % self.per_graph:
            raise ValueError(f"{self.per_graph} layers per graph don't divide {self.first_shared}")
        # opts device/dtype: "cpu"/"float32" runs this same decoder on the host, to check its
        # arithmetic against transformers' without a NeuronCore.
        if opts.get("device"):
            self.device = torch.device(opts["device"])
        else:
            self.device = torch.device("neuron", torch.neuron.current_device())
        dev = self.device
        self.on_neuron = self.device.type == "neuron"
        dtype = getattr(torch, opts.get("dtype", "bfloat16"))

        # Over several ranks the residual stream is split by tokens (sequence parallelism):
        # each projection's input is all-gathered and its output reduce-scattered.
        self.reduce: Any = _identity
        self.gather: Any = None
        self.allreduce: Any = _identity  # the KV-shared layers' rows aren't split by tokens
        if world > 1:
            import torch.distributed as dist
            import torch.distributed._functional_collectives as fc

            group: Any = dist.group.WORLD

            def scatter(x: Any) -> Any:
                return fc.reduce_scatter_tensor(x, "sum", 0, group)

            def gather(x: Any) -> Any:
                return fc.all_gather_tensor(x, 0, group)

            def allreduce(x: Any) -> Any:
                return fc.all_reduce(x, "sum", group)

            self.reduce, self.gather, self.allreduce = scatter, gather, allreduce
        # More ranks than query heads (each head on world / heads ranks, layer_shape): with
        # attn_row_split, in the joint pass's torch attention a head's ranks split its tokens
        # into blocks (rank r: block r // heads) instead of each computing the same attention
        # over all of them. The collectives of a block run over its ranks (one per head: b *
        # heads .. b * heads + heads - 1), the keys' and values' over a head's (one per block).
        heads = int(text.num_attention_heads)
        self.q_split = world // heads if world > heads and opts.get("attn_row_split") else 1
        # ...on joint passes of at least this many tokens: on shorter ones the keys' and values'
        # gather costs more than the attention it saves (1 x 32, JevBench one question).
        self.row_split_min = int(opts.get("attn_row_split_min", 512))
        self.row_collectives: tuple[Any, Any, Any] | None = None
        self._row_ids: dict[int, Any] = {}
        if self.q_split > 1:
            # every rank creates every group, in the same order
            blocks = [
                dist.new_group(list(range(b * heads, (b + 1) * heads))) for b in range(self.q_split)
            ]
            same = [dist.new_group(list(range(j, world, heads))) for j in range(heads)]
            block, head = blocks[rank // heads], same[rank % heads]

            def gather_rows(x: Any) -> Any:
                return fc.all_gather_tensor(x, 0, block)

            def reduce_rows(x: Any) -> Any:
                return fc.reduce_scatter_tensor(x, "sum", 0, block)

            def gather_heads(x: Any) -> Any:
                return fc.all_gather_tensor(x, 0, head)

            self.row_collectives = (gather_rows, reduce_rows, gather_heads)
        # The split pass (long states) runs the state's attention with the NKI flash kernel.
        self.nki_state = bool(opts.get("nki_state", True)) and self.on_neuron
        # Routed experts (neuron_moe_nki) on packed prompts of at least this many tokens; 0: off.
        # Off from moe_routed_max_world ranks on (opts; STRANDS_NEURON_MOE_ROUTED_MAX_WORLD).
        self.moe_routed_min = int(opts.get("moe_routed_min", 0)) if self.on_neuron else 0
        if world >= int(opts.get("moe_routed_max_world", 1 << 30)):
            self.moe_routed_min = 0
        if self.moe_routed_min:
            from .neuron_moe_nki import _kernels

            _kernels()  # wrapped outside the trace (neuron_moe_nki._kernels)
        # The questions' attention (all of the joint pass's) in neuron_attn_nki: attention_cte over
        # the state's keys plus a kernel over each question's own key tiles, on passes of at least
        # nki_joint_min tokens (STRANDS_NEURON_NKI_JOINT / _MIN; on by default for the checkpoints in
        # neuron.MEASURED). One trn2 device, 26B-A4B, JevBench 30 questions: +7 % at LNC=1 TP8 (from
        # 2,048 tokens), +10 % at LNC=2 TP4 (from 3,072); shorter passes are faster with torch's
        # attention. The kernel splits a rank's query heads over the logical core's physical cores
        # (or, with one head per rank at LNC=2 -- the 12B at TP16, E2B and E4B at TP8 -- its query
        # tiles) and takes head dims of 128..512 in steps of 128.
        self.nki_joint = (
            bool(opts.get("nki_joint", False))
            and self.on_neuron
            and all(s.head_dim % 128 == 0 and s.head_dim <= 512 for s in self.shapes.values())
        )
        self.nki_tiles = _lnc() if any(s.q_local % _lnc() for s in self.shapes.values()) else 1
        self.nki_joint, self.nki_joint_min = nki_joint_choice(
            self.nki_joint, _lnc(), self.nki_tiles, opts
        )
        self.nki_passes = 0  # passes that took the NKI joint path (stats(), for the tests)
        # ...and in the joint pass, attention_cte over the first of these many keys that holds
        # the states (opts nki_state_keys, neuron.NKI_STATE_KEYS; _state_cap), not all of the
        # pass's keys.
        self.state_keys = tuple(sorted(int(c) for c in opts.get("nki_state_keys", ())))
        if self.nki_joint:
            from .neuron_attn_nki import _kernel

            _kernel()  # wrapped outside the trace
        # STRANDS_NEURON_MLP_KERNEL=1: the MLP in nkilib's kernel (gate and up stored [2, in, out]).
        self.mlp_kernel = bool(opts.get("mlp_kernel", False)) and self.on_neuron
        # ...on buckets of at least this many tokens (the kernel is slower on short ones: one 159-token
        # request 61.7 -> 72.5 ms at TP2, while a 3,684-token one is 658.7 -> 622.3 ms).
        self.mlp_kernel_min = int(opts.get("mlp_kernel_min", 2048))
        sh = Shards(path)
        bf16 = dtype
        # A mixture of experts (enable_moe_block): the experts split over the ranks.
        self.top_k = int(text.top_k_experts) if getattr(text, "enable_moe_block", False) else 0
        # The MLP kernel is for dense layers: a mixture-of-experts layer keeps gate/up as one matrix.
        self.mlp_kernel = self.mlp_kernel and not self.top_k
        # Each layer's expert slots on this rank, (global id, part, parts): contiguous ranges, or by
        # measured load (opts expert_load, expert_placement), with opts expert_split more slots per
        # rank for parts of the busiest experts (expert_slots).
        local: list[list[tuple[int, int, int]]] = []
        self.expert_split = int(opts.get("expert_split", 0)) if opts.get("expert_load") else 0
        if (
            self.expert_split
            and self.on_neuron
            and (text.num_experts // world + self.expert_split) % _lnc()
        ):
            # find_nonzero_indices (the routed path's token lists) splits a rank's slots over the
            # logical core's physical cores
            raise ValueError(
                f"{text.num_experts // world + self.expert_split} expert slots per rank don't split"
                f" over {_lnc()} physical cores: STRANDS_NEURON_EXPERT_SPLIT must keep them even"
            )
        # Split experts on passes of fewer than expert_split_min tokens: only each rank's primary
        # slots, each on all its expert's tokens (_ffn_moe; the parts' slots cost more there
        # than the balance gains).
        self.expert_split_min = int(opts.get("expert_split_min", 0)) if self.expert_split else 0
        # The mixture-of-experts layers gather one normed copy of the rows, with ln_pre_ff /
        # ln_pre_ff_2 folded into the dense MLP's and the experts' gate/up rows
        # (moe_gather_once; _ffn_moe).
        self.moe_gather_once = bool(opts.get("moe_gather_once", False)) and bool(self.top_k)
        if self.top_k:
            if text.num_experts % world:
                raise ValueError(f"{text.num_experts} experts don't split over {world} ranks")
            local = [
                p[rank]
                for p in expert_slots(
                    opts.get("expert_load"),
                    len(self.layer_types),
                    text.num_experts,
                    world,
                    self.expert_split,
                )
            ]
        dup = max(1, world // text.num_attention_heads)  # ranks per query head (layer_shape)
        if dup & (dup - 1):
            raise ValueError(f"{world} ranks over {text.num_attention_heads} query heads")
        self.names = WEIGHT_NAMES + (MOE_NAMES if self.top_k else ())
        self.layers = []
        for i, lt in enumerate(self.layer_types):
            s = self.shapes[lt]
            p = f"layers.{i}."
            hd = s.head_dim
            shared = i >= self.first_shared
            # The MLP's width from the checkpoint: E2B's shared layers are double-wide.
            inter = sh.shape(p + "mlp.gate_proj.weight")[0]
            if inter % world:
                raise ValueError(f"layer {i}: intermediate size {inter} doesn't split over {world}")
            il = inter // world
            q = sh.get(p + "self_attn.q_proj.weight", rows=(s.q_lo * hd, (s.q_lo + s.q_local) * hd))
            kv = (s.kv_lo * hd, (s.kv_lo + s.kv_local) * hd)
            parts = [q]
            if not shared:  # a shared layer's k_proj, v_proj and k_norm, if in the file, are unused
                parts.append(sh.get(p + "self_attn.k_proj.weight", rows=kv))
                if not s.k_eq_v:
                    parts.append(sh.get(p + "self_attn.v_proj.weight", rows=kv))
                elif sh.has(p + "self_attn.v_proj.weight"):
                    raise ValueError(f"layer {i}: attention_k_eq_v but the checkpoint has a v_proj")
            gate = sh.get(p + "mlp.gate_proj.weight", rows=(rank * il, (rank + 1) * il))
            up = sh.get(p + "mlp.up_proj.weight", rows=(rank * il, (rank + 1) * il))
            w = {
                "w_qkv": torch.cat(parts, 0),
                "w_o": sh.get(
                    p + "self_attn.o_proj.weight", cols=(s.q_lo * hd, (s.q_lo + s.q_local) * hd)
                ),
                "w_gu": torch.cat([gate, up], 0),
                "w_down": sh.get(p + "mlp.down_proj.weight", cols=(rank * il, (rank + 1) * il)),
                "ln_in": sh.get(p + "input_layernorm.weight"),
                "ln_post_attn": sh.get(p + "post_attention_layernorm.weight"),
                "ln_pre_ff": sh.get(p + "pre_feedforward_layernorm.weight"),
                "ln_post_ff": sh.get(p + "post_feedforward_layernorm.weight"),
                "q_norm": sh.get(p + "self_attn.q_norm.weight"),
                "scalar": sh.get(p + "layer_scalar"),
            }
            if not shared:
                w["k_norm"] = sh.get(p + "self_attn.k_norm.weight")
            if self.ple_dim:  # whole on every rank
                w["w_pg"] = sh.get(p + "per_layer_input_gate.weight")
                w["w_pp"] = sh.get(p + "per_layer_projection.weight")
                w["ln_ple"] = sh.get(p + "post_per_layer_input_norm.weight")
            # Duplicated heads' outputs sum to one head's: a power-of-two scale, exact.
            w["w_o"] = w["w_o"] / dup
            for k in ("w_qkv", "w_o", "w_gu", "w_down", "w_pg", "w_pp"):
                if k in w:  # [in, out]: `x @ W.t()` transposes every weight block per call
                    w[k] = w[k].t()
            if self.mlp_kernel:
                w["w_gu"] = torch.stack([gate.t(), up.t()])
            if self.moe_gather_once:  # w_gu [D, 2I]: its rows times ln_pre_ff, in float32
                w["w_gu"] = w["w_gu"].float() * w["ln_pre_ff"].float()[:, None]
            if self.top_k:
                ids = [e for e, _, _ in local[i]]
                w.update(
                    {
                        "r_proj": sh.get(p + "router.proj.weight").t(),  # [D, E]
                        "r_scale": sh.get(p + "router.scale"),
                        "r_pes": sh.get(p + "router.per_expert_scale"),
                        # [E, 2I, D] and [E, D, I] in the checkpoint; [D, n, 2I], [n, I, D] here.
                        "e_gu": sh.rows(p + "experts.gate_up_proj", ids).permute(2, 0, 1),
                        "e_down": sh.rows(p + "experts.down_proj", ids).transpose(1, 2),
                        "ln_post_ff_1": sh.get(p + "post_feedforward_layernorm_1.weight"),
                        "ln_post_ff_2": sh.get(p + "post_feedforward_layernorm_2.weight"),
                        "ln_pre_ff_2": sh.get(p + "pre_feedforward_layernorm_2.weight"),
                    }
                )
                if self.moe_gather_once:  # e_gu [D, n, 2I]
                    w["e_gu"] = w["e_gu"].float() * w["ln_pre_ff_2"].float()[:, None, None]
            layer = {k: v.to(bf16).contiguous().to(dev) for k, v in w.items()}
            if self.top_k:
                slots = torch.tensor(local[i], dtype=torch.float32)  # [n, 3]
                # Without split experts, the ids alone ([n], contiguous): the graphs of the
                # contiguous layout.
                ids_t = slots.t() if self.expert_split else slots[:, 0]
                layer["e_ids"] = ids_t.contiguous().to(dev)
            self.layers.append({k: layer.get(k) for k in self.names})
        vocab = text.vocab_size
        if vocab % world:
            raise ValueError(f"vocabulary {vocab} doesn't split over {world} ranks")
        vl = vocab // world
        self.vocab_lo = rank * vl
        self.table = (
            sh.get("embed_tokens.weight", rows=(rank * vl, (rank + 1) * vl))
            .to(bf16)
            .contiguous()
            .to(dev)
        )
        # Gemma4TextScaledWordEmbedding: sqrt(hidden) in the weights' dtype (bf16: 73.5).
        self.scale = torch.tensor(text.hidden_size**0.5, dtype=torch.float32).to(bf16).to(dev)
        self.norm = sh.get("norm.weight").to(bf16).to(dev)
        if self.ple_dim:
            # The per-layer embeddings [vocab, layers x 256] (4.7 GB for E2B), their sqrt(256)
            # scale in bf16, the model projection [D, layers x 256] and its norm.
            self.ple_table = sh.get("embed_tokens_per_layer.weight").to(bf16).contiguous().to(dev)
            self.ple_scale = torch.tensor(self.ple_dim**0.5, dtype=torch.float32).to(bf16).to(dev)
            proj = sh.get("per_layer_model_projection.weight").t()
            self.ple_proj = proj.to(bf16).contiguous().to(dev)
            self.ple_norm = sh.get("per_layer_projection_norm.weight").to(bf16).to(dev)
        # The vision tower (~0.4 B parameters): each encoder layer split over the ranks by heads
        # and MLP columns (over fewer groups of ranks when they don't divide: neuron_vision), or
        # the 12B's encoder-free embedder, whole; every rank splices the soft tokens into its own
        # token slice.
        self.vision: dict[str, Any] | None = None
        vc = getattr(config, "vision_config", None)
        # The host decided (neuron_vision.vision_problem) that the tower loads and splits over
        # the ranks: opts["vision"] is that decision.
        if opts.get("vision") and vc is not None:
            from .neuron_vision import VisionTables, load_vision

            self.vision = load_vision(sh.get_full, vc, bf16, dev, world, rank)
            self.vision_cfg = vc
            if self.vision["kind"] == "tower":
                self.vision_tables = VisionTables(vc, bf16)

        # cos and sin tables from transformers' own rotary embedding, as the reference computes
        # them (float32, then bf16), for every position a bucket can hold.
        rot = _rotary_embedding(text)
        n = int(opts.get("max_positions", 32768 + 4096))
        pos = torch.arange(n).view(1, -1)
        dummy = torch.zeros(1, dtype=bf16)
        tabs, host = {}, []
        for lt in ("sliding_attention", "full_attention"):
            c, s_ = rot(dummy, pos, lt)
            host += [t[0].contiguous().view(torch.uint8).numpy().tobytes() for t in (c, s_)]
            tabs[lt] = (c[0].contiguous().to(dev), s_[0].contiguous().to(dev))
        self.cos_s, self.sin_s = tabs["sliding_attention"]
        self.cos_f, self.sin_f = tabs["full_attention"]
        # The host tables' digest (stats(): the tests compare it across fresh backends).
        self.rope_md5 = hashlib.md5(b"".join(host), usedforsecurity=False).hexdigest()

        self._fns: dict[Any, Any] = {}
        self.compile_s: dict[str, float] = {}
        # The running image request's soft tokens (_image_rows), for its later passes; dropped
        # after its last pass (forward).
        self._soft_key: Any = None
        self._soft: Any = None

    # The graphs, one per (kind, bucket); static ints are bound in closures.
    def _fn(self, key: tuple[Any, ...]) -> Any:
        import functools

        import torch

        if key in self._fns:
            return self._fns[key]
        kind = key[0]
        red, gat = self.reduce, self.gather
        n_layers = len(self.layer_types)
        shared = self.first_shared < n_layers
        if kind == "embed":
            f: Any = functools.partial(
                embed,
                vocab_lo=self.vocab_lo,
                reduce=red,
                allreduce=self.allreduce if self.world > 1 else None,
                ple_layers=(self.first_shared, n_layers - self.first_shared),
                ple_dim=self.ple_dim,
                eps=self.eps,
                world=self.world,
                rank=self.rank,
            )
        elif kind == "splice":
            f = functools.partial(splice, world=self.world, rank=self.rank)
        elif kind in ("v_patch", "v_layer", "v_pool", "v_unified"):
            from .neuron_vision import unified_embed, vision_layer, vision_patch, vision_pool

            vc = self.vision_cfg
            assert self.vision is not None
            if kind == "v_patch":
                f = vision_patch
            elif kind == "v_unified":
                f = functools.partial(unified_embed, eps=float(vc.rms_norm_eps))
            elif kind == "v_layer":
                f = functools.partial(
                    vision_layer,
                    heads=int(self.vision["heads"]),
                    eps=float(vc.rms_norm_eps),
                    reduce=self.allreduce if self.world > 1 else None,
                )
            else:
                f = functools.partial(
                    vision_pool, root=float(vc.hidden_size) ** 0.5, eps=float(vc.rms_norm_eps)
                )
        elif kind == "final":
            f = functools.partial(final, eps=self.eps, gather=gat, at_rows=shared)
        elif kind == "rows":
            f = functools.partial(rows_of, state_len=key[1], gather=gat)
        elif kind == "shared":
            types = key[1]
            f = functools.partial(
                shared_block,
                shapes=tuple(self.shapes[t] for t in types),
                full=tuple(t == "full_attention" for t in types),
                eps=self.eps,
                reduce=self.allreduce,
            )
        elif kind == "block":
            _, types, sb, _pb, *cap = key
            kcap = cap[0] if cap else 0
            f = functools.partial(
                decoder_block,
                shapes=tuple(self.shapes[t] for t in types),
                full=tuple(t == "full_attention" for t in types),
                state_len=sb,
                eps=self.eps,
                reduce=red,
                q_chunk=self.q_chunk,
                gather=gat,
                nki_state=self.nki_state and sb > 0,
                top_k=self.top_k,
                moe_routed_min=self.moe_routed_min,
                moe_kw=self._moe_kw(),
                n_ple=len(types) if self.ple_dim else 0,
                return_kv=shared,
                mlp_kernel=self.mlp_kernel and sb + _pb >= self.mlp_kernel_min,
                nki_joint=self.nki_joint and sb + _pb >= self.nki_joint_min,
                state_keys=kcap,
                **self._row_split(sb, _pb),
            )
        else:
            _, lt, sb, _pb, *cap = key
            kcap = cap[0] if cap else 0
            f = functools.partial(
                decoder_layer,
                shape=self.shapes[lt],
                state_len=sb,
                eps=self.eps,
                reduce=red,
                q_chunk=self.q_chunk,
                gather=gat,
                nki_state=self.nki_state and sb > 0,
                top_k=self.top_k,
                moe_routed_min=self.moe_routed_min,
                moe_kw=self._moe_kw(),
                return_kv=shared,
                mlp_kernel=self.mlp_kernel and sb + _pb >= self.mlp_kernel_min,
                nki_joint=self.nki_joint and sb + _pb >= self.nki_joint_min,
                state_keys=kcap,
                **self._row_split(sb, _pb),
            )
        if self.compiled and self.on_neuron:
            f = torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
        self._fns[key] = f
        return f

    def _moe_kw(self) -> dict[str, Any] | None:
        """decoder_layer's moe_kw (_ffn_moe's gather_once / primary / split_min), or None when
        both are off (the graphs of before)."""
        if not (self.moe_gather_once or self.expert_split_min):
            return None
        kw: dict[str, Any] = {"gather_once": self.moe_gather_once}
        if self.expert_split_min:
            kw["primary"] = self.text.num_experts // self.world
            kw["split_min"] = self.expert_split_min
        return kw

    def _state_cap(self, sb: int, pb: int, qid: np.ndarray) -> int:
        """The keys attention_cte runs over in a joint pass with NKI joint attention: the
        smallest of opts nki_state_keys (a ladder of key counts) that holds every state token and
        is below the bucket's own key tiles, else 0 (all of them). The states must come first in
        the pass (neuron.pack_many's states_first), as the backend packs them with the ladder
        set. Each step is its own graphs per bucket, one per layer: as blocks of layers, the
        steps' code and DMA rings don't fit a core's device memory with every bucket loaded."""
        if not self.state_keys or sb or not (self.nki_joint and pb >= self.nki_joint_min):
            return 0
        tk = -(-pb // 512) * 512
        n = int(np.flatnonzero(np.asarray(qid) <= STATE)[-1]) + 1
        return next((c for c in self.state_keys if n <= c < tk), 0)

    def _row_split(self, sb: int, pb: int) -> dict[str, Any]:
        """decoder_layer's q_split / row_collectives for a bucket: the joint pass's torch
        attention only (the split pass and NKI joint attention keep every row on every rank)."""
        if self.q_split == 1 or sb or pb < self.row_split_min:
            return {}
        if self.nki_joint and pb >= self.nki_joint_min:
            return {}
        return {"q_split": self.q_split, "row_collectives": self.row_collectives}

    def forward(self, batch: dict[str, np.ndarray]) -> tuple[np.ndarray | None, dict[str, float]]:
        """One packed pass; returns the final-norm rows (rank 0) and timings. The rank keeps an
        image request's soft tokens only after a pass of it that is not its last
        (images["last"] false); after any other pass, or one that fails, it holds none, so no
        request's image embeddings stay on the device past the request. If the host stops a
        request between its passes (a timeout, a failed send, another rank's error), the rank
        keeps that request's soft tokens until its next pass, which drops them: no later request
        can reuse them, since each request's key is new."""
        imgs: Any = batch.get("images")
        try:
            out = self._forward(batch)
        except BaseException:
            self._soft_key = self._soft = None
            raise
        if imgs is None or imgs.get("last", True):
            self._soft_key = self._soft = None
        return out

    def _forward(self, batch: dict[str, np.ndarray]) -> tuple[np.ndarray | None, dict[str, float]]:
        import torch

        dev = self.device
        sb, pb = int(batch["state_bucket"]), int(batch["question_bucket"])
        t0 = time.time()
        ids = torch.from_numpy(batch["ids"]).to(dev)
        pos = torch.from_numpy(batch["positions"]).to(dev)
        state_valid = torch.from_numpy(batch["state_valid"]).to(dev)
        qid = torch.from_numpy(batch["qid"]).to(dev)
        rows = torch.from_numpy(batch["rows"]).to(dev)
        if self.nki_joint and sb + pb >= self.nki_joint_min:
            from .neuron_attn_nki import batch_tables

            tabs = batch_tables(batch["qid"], sb, batch["state_valid"], self.nki_tiles)
            cap = self._state_cap(sb, pb, batch["qid"])
            a_rows, a_tiles, a_state = (torch.from_numpy(x).to(dev) for x in tabs)
            self.nki_passes += 1
        else:  # unused by the graphs: placeholders of fixed shape
            cap = 0
            a_rows = a_tiles = a_state = state_valid
            if self._row_split(sb, pb):  # this rank's block of query rows
                t = sb + pb
                if t not in self._row_ids:
                    n = t // self.q_split
                    b = self.rank // (self.world // self.q_split)
                    self._row_ids[t] = torch.arange(b * n, (b + 1) * n, dtype=torch.int64).to(dev)
                a_rows = self._row_ids[t]
        kcap = (cap,) if cap else ()  # the graphs' key (and their attention_cte's keys)
        timings: dict[str, float] = {}
        n_layers, ns = len(self.layer_types), self.first_shared
        imgs: dict[str, Any] | None = batch.get("images")  # type: ignore[assignment]
        ple = None
        img_args: tuple[Any, ...] = ()
        if self.ple_dim and imgs is not None:
            # Per-layer inputs see the pad token's id at an image's placeholders (Gemma4Model's
            # llm_input_ids) and the merged embeddings: the soft tokens go in inside the embed graph.
            where_np = np.asarray(imgs["where"])
            ids_np = np.where(where_np >= 0, int(self.text.pad_token_id), batch["ids"])
            batch = {**batch, "ids": ids_np.astype(batch["ids"].dtype)}
            ids = torch.from_numpy(batch["ids"]).to(dev)
            img_args = (self._image_rows(imgs, timings), torch.from_numpy(where_np).to(dev))
        if self.ple_dim:
            ids_local = None
            if self.world > 1:  # this rank's token slice, as the reduce-scatter leaves it
                t_loc = (sb + pb) // self.world
                part = batch["ids"][self.rank * t_loc : (self.rank + 1) * t_loc]
                ids_local = torch.from_numpy(part.copy()).to(dev)
            ple = (self.ple_table, self.ple_scale, self.ple_proj, self.ple_norm, rows, ids_local)
        h, cs, ss, cf, sf, *ples = self._timed(
            ("embed", sb + pb, int(rows.shape[0])),
            timings,
            ids,
            pos,
            self.table,
            self.scale,
            self.cos_s,
            self.sin_s,
            self.cos_f,
            self.sin_f,
            ple,
            *img_args,
        )
        if imgs is not None and not img_args:
            h = self._timed(
                ("splice", sb + pb, int(imgs["where_n"])),
                timings,
                h,
                self._image_rows(imgs, timings),
                torch.from_numpy(imgs["where"]).to(dev),
            )
        ple_ns, ple_sh = ples[:ns], ples[ns:]
        # The last non-shared layer of each type stores the keys and values the shared ones reuse.
        stores = {
            t: max(i for i in range(ns) if self.layer_types[i] == t) for t in set(self.layer_types)
        }
        stored: dict[str, tuple[Any, Any]] = {}
        # Block graphs for the joint (short) buckets. The split (long) buckets and the state-key
        # ladder's passes keep one graph per layer: block graphs for every long bucket, or for
        # every step of the ladder, don't fit the device memory of one process.
        if self.per_graph > 1 and sb == 0 and not kcap:
            for a in range(0, ns, self.per_graph):
                types = tuple(self.layer_types[a : min(a + self.per_graph, ns)])
                ws = [self.layers[i][k] for i in range(a, a + len(types)) for k in self.names]
                out = self._timed(
                    ("block", types, sb, pb, *kcap),
                    timings,
                    h,
                    cs,
                    ss,
                    cf,
                    sf,
                    state_valid,
                    qid,
                    a_rows,
                    a_tiles,
                    a_state,
                    *ws,
                    *ple_ns[a : a + len(types)],
                )
                if ns == n_layers:
                    h = out
                    continue
                h, *kv = out
                for j, t in enumerate(sorted(set(types), key=lambda t: t == "full_attention")):
                    if a <= stores[t] < a + len(types):
                        stored[t] = (kv[2 * j], kv[2 * j + 1])
        else:
            for i, lt in enumerate(self.layer_types[:ns]):
                w = self.layers[i]
                c, s = (cf, sf) if lt == "full_attention" else (cs, ss)
                out = self._timed(
                    ("layer", lt, sb, pb, *kcap),
                    timings,
                    h,
                    *[w[k] for k in WEIGHT_NAMES],
                    c,
                    s,
                    state_valid,
                    qid,
                    a_rows,
                    a_tiles,
                    a_state,
                    ple_ns[i] if ple_ns else None,
                    *[w[k] for k in self.names[len(WEIGHT_NAMES) :]],
                )
                if ns == n_layers:
                    h = out
                    continue
                h, k, v = out
                if stores[lt] == i:
                    stored[lt] = (k, v)
        if ns < n_layers:
            hr, bias, csr, ssr, cfr, sfr = self._timed(
                ("rows", sb, sb + pb, int(rows.shape[0])),
                timings,
                h,
                pos,
                qid,
                state_valid,
                rows,
                self.cos_s,
                self.sin_s,
                self.cos_f,
                self.sin_f,
            )
            (ks, vs), (kf, vf) = stored["sliding_attention"], stored["full_attention"]
            for a in range(ns, n_layers, self.shared_per_graph):
                types = tuple(self.layer_types[a : a + self.shared_per_graph])
                ws = [self.layers[i][k] for i in range(a, a + len(types)) for k in SHARED_NAMES]
                hr = self._timed(
                    ("shared", types, sb + pb, int(rows.shape[0])),
                    timings,
                    hr,
                    bias,
                    csr,
                    ssr,
                    cfr,
                    sfr,
                    ks,
                    vs,
                    kf,
                    vf,
                    *ws,
                    *ple_sh[a - ns : a - ns + len(types)],
                )
            h = hr
        out = self._timed(("final", int(rows.shape[0]), sb + pb), timings, h, rows, self.norm)
        res = out.cpu().numpy() if self.rank == 0 else None
        if self.on_neuron:
            torch.neuron.synchronize()
        timings["forward_s"] = time.time() - t0
        return res, timings

    def _image_rows(self, imgs: dict[str, Any], timings: dict[str, float]) -> Any:
        """Every image's soft tokens [N, D] in prompt order, from the vision tower (one image at a
        time: each padded to the processor's fixed patch count, so one graph shape). A request
        whose questions take several passes encodes its images on the first (imgs["key"], the
        request's id); its later passes send no pixels and reuse those soft tokens. They are kept
        only until the request's last pass (forward)."""
        if self.vision is None:
            raise ValueError("this rank has no vision tower")
        key = imgs.get("key")
        if imgs.get("pixels") is None:
            if key is None or self._soft_key != key:
                raise ValueError("an image pass without pixels, and no soft tokens for it")
            timings["vision_reused"] = timings.get("vision_reused", 0.0) + 1
            return self._soft
        rows = self._encode_images(imgs, timings)
        self._soft_key, self._soft = key, rows
        return rows

    def _encode_images(self, imgs: dict[str, Any], timings: dict[str, float]) -> Any:
        import torch

        t0 = time.time()
        v, dev, out = self.vision, self.device, []
        assert v is not None
        if v["kind"] == "unified":  # the 12B: one graph per image, its patches already merged
            from .neuron_vision import UNIFIED_NAMES

            for px, pos, n in zip(imgs["pixels"], imgs["positions"], imgs["soft"], strict=True):
                p = torch.from_numpy(pos)
                valid = (p != -1).all(dim=-1).to(torch.float32)
                o = self._timed(
                    ("v_unified", int(px.shape[0])),
                    timings,
                    torch.from_numpy(px).to(dev),
                    p.clamp(min=0).to(dev),
                    valid.to(dev),
                    *[v[k] for k in UNIFIED_NAMES],
                )
                out.append(o[: int(n)])
            if self.on_neuron:
                torch.neuron.synchronize()
            timings["vision_s"] = timings.get("vision_s", 0.0) + time.time() - t0
            return torch.cat(out) if len(out) > 1 else out[0]
        from .neuron_vision import CLIP_NAMES

        for px, pos, n in zip(imgs["pixels"], imgs["positions"], imgs["soft"], strict=True):
            soft = int(px.shape[0]) // (int(self.vision_cfg.pooling_kernel_size) ** 2)
            tb = self.vision_tables(torch.from_numpy(pos), soft)
            pxd = torch.from_numpy(px).to(dev)
            cos, sin = tb["cos"].to(dev), tb["sin"].to(dev)
            pad, bias = tb["pad"].to(dev), tb["bias"].to(dev)
            h = self._timed(
                ("v_patch", soft), timings, pxd, tb["pos"].to(dev), pad, v["w_in"], v["table"]
            )
            for lw in v["layers"]:
                h = self._timed(
                    ("v_layer", soft),
                    timings,
                    h,
                    cos,
                    sin,
                    bias,
                    *[lw[k] for k in VISION_LAYER_NAMES],
                    *[lw[k] for k in CLIP_NAMES if k in lw],
                )
            o = self._timed(
                ("v_pool", soft),
                timings,
                h,
                pad,
                tb["pool"].to(dev),
                v["std_bias"],
                v["std_scale"],
                v["w_proj"],
            )
            out.append(o[: int(n)])
        if self.on_neuron:
            torch.neuron.synchronize()
        timings["vision_s"] = timings.get("vision_s", 0.0) + time.time() - t0
        return torch.cat(out) if len(out) > 1 else out[0]

    def _timed(self, key: tuple[Any, ...], timings: dict[str, float], *args: Any) -> Any:
        """Runs the graph for `key`, timing its first call (the compile) per bucket."""
        import torch

        if key[0] in ("block", "shared"):
            name = f"{key[0]}{len(key[1])}/" + "/".join(map(str, key[2:]))
        else:
            name = "/".join(map(str, key))
        if key[0] in ("embed", "final", "splice", "v_patch", "v_layer", "v_pool", "v_unified"):
            fn = self._fn((key[0],))
        elif key[0] in ("rows", "shared"):
            fn = self._fn(key[:2])
        else:
            fn = self._fn(key)
        if name in self.compile_s:
            return fn(*args)
        t = time.time()
        out = fn(*args)
        if self.on_neuron:
            torch.neuron.synchronize()
        self.compile_s[name] = time.time() - t
        timings["compile:" + name] = self.compile_s[name]
        return out


def join_group(rank: int, world: int, store: str, backend: str = "neuron") -> None:
    """Joins the ranks' process group through a file store at path `store`. The rendezvous
    then opens no socket: env:// rendezvous would start a TCP store that listens on every
    interface, whatever MASTER_ADDR says, unauthenticated, for as long as the group lives."""
    import torch.distributed as dist

    dist.init_process_group(
        backend=backend, store=dist.FileStore(store, world), rank=rank, world_size=world
    )


# glibc's mallopt parameters (malloc.h).
_M_TRIM_THRESHOLD, _M_MMAP_THRESHOLD = -1, -3


def _host_malloc(mmap_threshold: int) -> None:
    """Fixes glibc's mmap threshold (and its trim threshold) at `mmap_threshold` bytes (0 leaves
    glibc's defaults), first thing in worker_main: before the rank imports torch-neuronx and the
    Neuron runtime loads anything. (A spawned rank has already re-imported the parent's main
    module, which may have imported torch; the setting still covers every allocation after it,
    which includes all of the runtime's.) At each graph's first run the runtime builds
    that graph's DMA descriptor rings and collective contexts: many large allocations, kept for
    the process's life or freed after the load. glibc's threshold starts at 128 KiB but rises with
    each large block freed (up to 32 MiB); past that, these come from the heap, where their pages
    become resident and what the load frees isn't returned. Below a fixed threshold they are
    separate mappings: pages never written take no memory, and a freed block goes back at once.
    E4B, 4 cores, LNC=2: 17.9 -> 8.2 GB per rank after JevBench 1 and 30 questions and Typed
    Decisions, requests per second unchanged (jemalloc measured the same)."""
    if mmap_threshold <= 0:
        return
    import ctypes

    try:
        mallopt = ctypes.CDLL("libc.so.6").mallopt
    except (OSError, AttributeError):  # not glibc
        return
    # The host checked the range (neuron.mmap_threshold); glibc returns 1 when it takes a value.
    for param in (_M_MMAP_THRESHOLD, _M_TRIM_THRESHOLD):
        if mallopt(param, ctypes.c_int(mmap_threshold)) != 1:
            raise ValueError(f"glibc refused an mmap threshold of {mmap_threshold} bytes")


def worker_main(
    rank: int, world: int, store: str, path: str, opts: dict[str, Any], conn: Any
) -> None:
    """A rank's process: joins the process group (through the file store at path `store`),
    loads its shard, then answers the backend's messages on its pipe until told to stop.
    Rank 0 replies with the rows; every rank reports errors. An answer and an error carry their
    request's id."""
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_WORLD_SIZE=str(world),
        # torch-neuronx takes the Neuron runtime's root address (NEURON_RT_ROOT_COMM_ID, unless
        # set) from MASTER_ADDR; the process group itself meets through the file store.
        MASTER_ADDR="127.0.0.1",
    )
    for k, v in (opts.get("env") or {}).items():
        os.environ[k] = str(v)
    try:
        _host_malloc(int(opts.get("mmap_threshold", 0)))  # a refused value: a start error
        import torch

        # 16+ ranks share the host: a few threads each, not one per core each.
        host_threads(int(opts.get("threads", 4)))
        torch._dynamo.config.cache_size_limit = 1024  # noqa: SLF001
        torch._dynamo.config.accumulated_cache_size_limit = 4096  # noqa: SLF001
        if world > 1:
            join_group(rank, world, store)
        torch.set_grad_enabled(False)
        r = Rank(path, world, rank, opts)
        conn.send(("ready", rank))
    except Exception:
        conn.send(("error", None, rank, traceback.format_exc()))  # no request yet
        return
    parent = os.getppid()
    while True:
        if not conn.poll(5):
            # The backend's process is gone (killed, or a server stopped without close()):
            # leave rather than hold the NeuronCore.
            if os.getppid() != parent:
                break
            continue
        msg = conn.recv()
        if msg[0] == "stop":
            break
        if msg[0] == "sync":
            # After a request that failed or timed out: this rank has left it, with its device work.
            try:
                if r.on_neuron:
                    torch.neuron.synchronize()
                conn.send(("synced", msg[1], rank))
            except Exception:
                conn.send(("error", msg[1], rank, traceback.format_exc()))
            continue
        if msg[0] == "stats":
            st: dict[str, Any] = {
                "rank": rank,
                "compile_s": dict(r.compile_s),
                "nki_joint_passes": r.nki_passes,
                "nki_tiles": r.nki_tiles,
                "rope_md5": r.rope_md5,
            }
            try:
                from torch.neuron import memory as mem

                torch.neuron.synchronize()
                st["max_memory_allocated"] = int(mem.max_memory_allocated())
                st["memory_allocated"] = int(mem.memory_allocated())
                st["max_memory_reserved"] = int(mem.max_memory_reserved())
            except Exception as e:
                st["memory_error"] = repr(e)
            conn.send(("stats", msg[1], rank, st))
            continue
        if msg[0] == "profile":
            # torch.profiler with a Neuron session on rank 0 (runtime and, if asked, device
            # traces for Neuron Explorer); the other ranks run the same passes unprofiled.
            _, req, batch, outdir, modes, reps = msg
            try:
                with torch.inference_mode():
                    r.forward(batch)  # warm
                    if rank == 0:
                        from torch.profiler import ProfilerActivity, profile
                        from torch_neuronx.profiling import NeuronConfig, ProfileMode

                        os.makedirs(outdir, exist_ok=True)
                        cfg = NeuronConfig(
                            modes=[ProfileMode(m) for m in modes], profile_output_dir=outdir
                        )
                        with profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                            experimental_config=cfg,
                        ) as prof:
                            times = [r.forward(batch)[1]["forward_s"] for _ in range(reps)]
                        prof.export_chrome_trace(os.path.join(outdir, "framework_trace.json"))
                        with open(os.path.join(outdir, "key_averages.txt"), "w") as f:
                            f.write(
                                prof.key_averages().table(
                                    sort_by="self_cpu_time_total", row_limit=40
                                )
                            )
                        conn.send(("result", req, None, {"profiled_forward_s": times}))
                    else:
                        for _ in range(reps):
                            r.forward(batch)
            except Exception:
                conn.send(("error", req, rank, traceback.format_exc()))
            continue
        if msg[0] == "forward":
            _, req, batch = msg
            try:
                with torch.inference_mode():
                    out, timings = r.forward(batch)
                if rank == 0:
                    conn.send(("result", req, out, timings))
            except Exception:
                conn.send(("error", req, rank, traceback.format_exc()))
    if world > 1:
        import torch.distributed as dist

        dist.destroy_process_group()
