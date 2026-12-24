"""Attention under prefix_bidir for the Neuron backend without the [T, T] score matrix.

A packed pass lays out the state's tokens, then each question's, back to back. A query row sees the
state's keys [0, S) and, for a question's row, its own question's keys [qs, qe): two disjoint
ranges. `_attend` (neuron_model) computes the full [T, T] score matrix under a [T, T] mask; with
many questions most of it is masked. `strands_attention` runs it in two NKI calls instead:

1. The NKI Library's attention_cte over every query row and the keys that can hold the state (all
   of the pass's keys in the joint pass), each row bounded to the state's keys [0, S) by
   bound_min / bound_max so that the keys past it weigh nothing, returning its float32 output and
   softmax statistics (cache_softmax).
2. `strands_merge` (this module's kernel): for each 128-row query tile, a runtime loop
   (nl.fori_loop) over the 512-key tiles that hold the tile's rows' questions (one to three for
   short questions; none for the state's and padding rows). Each key tile: q k^T over the head
   dimension in 128-row chunks (PSUM, float32), each row's question range masked with
   range_select, online softmax in float32 continuing from attention_cte's max and sum, the
   probabilities in bf16 for P V (float32 in PSUM), the output rescaled in float32; then the
   output normalised and cast to bf16. At LNC=2 the query heads split over the two physical
   cores; both run the same trip counts.

`attn_tables` / `batch_tables` build the per-row ranges and the per-tile trip bounds on the host
from the packing. `reference` is the numpy oracle (as `_attend`), `tools/neuron/sim_attn.py` runs
both kernels on the NKI simulator against it. Imports of nki, nkilib and torch-neuronx happen on
first use, so this module imports anywhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np

P = 128  # query rows per tile, head-dim rows per matmul chunk
KT = 512  # keys per tile
FMIN = -3.4028235e38  # range_select's fill value (float32 min)
_CACHE: dict[Any, Any] = {}


def attn_tables(
    n_rows: int,
    state_len: int,
    spans: list[tuple[int, int, int]],
    state_ranges: np.ndarray | None = None,
    tile_multiple: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """The kernel's mask tables for `n_rows` query rows (padded to whole 128-row tiles, and to a
    multiple of `tile_multiple` tiles: the merge kernel splits the tiles over the physical cores
    when the heads don't split over them) that all see
    keys [0, state_len), where spans (row_start, row_end, key_start) give a question's rows and its
    keys [key_start, key_start + row_end - row_start). With `state_ranges` [n_rows, 2] each row
    sees its own state's keys [lo, hi) instead (several requests packed in one pass).

    Returns rows [Tq, 4] float32: (lo, hi, qs, qe) per row (qs = qe = 0: no question keys), and
    tiles [1, 2 * Tq / 128] int32: each query tile's question key tiles [lo, hi) (lo = hi: none)."""
    if state_len < 1:
        raise ValueError("the kernel needs at least one state key per row")
    tq = -(-n_rows // (P * tile_multiple)) * P * tile_multiple
    rows = np.zeros((tq, 4), dtype=np.float32)
    rows[:, 1] = state_len
    if state_ranges is not None:
        if (state_ranges[:, 1] <= state_ranges[:, 0]).any():
            raise ValueError("the kernel needs at least one state key per row")
        rows[:n_rows, 0:2] = state_ranges
    for r0, r1, k0 in spans:
        rows[r0:r1, 2] = k0
        rows[r0:r1, 3] = k0 + (r1 - r0)
    nt = tq // P
    tiles = np.zeros((1, 2 * nt), dtype=np.int32)
    for t in range(nt):
        r = rows[t * P : (t + 1) * P]
        q = r[r[:, 3] > r[:, 2]]
        if len(q):
            tiles[0, 2 * t] = int(np.min(q[:, 2])) // KT
            tiles[0, 2 * t + 1] = -(-int(np.max(q[:, 3])) // KT)
    if tile_multiple > 1:
        # The physical cores take every tile_multiple-th query tile (core c: tiles i *
        # tile_multiple + c), so the tiles that run side by side are neighbours and their
        # question key tiles mostly coincide. Their loops must run the same trip counts (they
        # synchronise inside the kernel; uneven counts hang on the device), so the i-th tile of
        # every core loops over the union of their key tiles. The extra key tiles are masked for
        # its rows (range_select), so the result is the same.
        per = nt // tile_multiple
        for i in range(per):
            idx = [i * tile_multiple + c for c in range(tile_multiple)]
            live = [j for j in idx if tiles[0, 2 * j + 1] > tiles[0, 2 * j]]
            if not live:
                continue
            lo = min(int(tiles[0, 2 * j]) for j in live)
            hi = max(int(tiles[0, 2 * j + 1]) for j in live)
            for j in idx:
                tiles[0, 2 * j], tiles[0, 2 * j + 1] = lo, hi
    return rows, tiles


def batch_tables(
    qid: np.ndarray, state_bucket: int, state_valid: np.ndarray, tile_multiple: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """attn_tables for one packed pass (neuron.pack / pack_joint / pack_many): the joint pass's
    rows are all its tokens (qid STATE - r for request r's state, a question's index, -1 for
    padding; state_valid each token's request, as its state's qid), each row bounded to its own
    request's state; the split pass's are its question bucket, after a state bucket of
    `state_bucket` keys whose first state_valid.sum() are the state's. Also returns the total
    state length S as [1] float32."""
    qid = np.asarray(qid)
    ranges = None
    if state_bucket == 0:
        from .neuron_model import STATE

        s, base = int((qid <= STATE).sum()), 0
        seg = np.asarray(state_valid)
        if seg.shape == qid.shape and (qid < STATE).any():
            ranges = np.zeros((len(qid), 2), dtype=np.float32)
            for code in np.unique(seg):
                idx = np.nonzero(qid == code)[0]
                ranges[seg == code] = (idx[0], idx[-1] + 1)
    else:
        s, base = int(np.asarray(state_valid).sum()), state_bucket
    spans: list[tuple[int, int, int]] = []
    idx = np.nonzero(qid >= 0)[0]
    if len(idx):
        cut = np.nonzero(np.diff(qid[idx]) != 0)[0] + 1
        for run in np.split(idx, cut):
            r0, r1 = int(run[0]), int(run[-1]) + 1
            spans.append((r0, r1, base + r0))
    rows, tiles = attn_tables(len(qid), s, spans, ranges, tile_multiple)
    return rows, tiles, np.array([float(s)], dtype=np.float32)


def _build_kernel(ncores: int = 1) -> Any:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit  # type: ignore[untyped-decorator]
    def strands_merge(
        qt: Any, kt: Any, v: Any, o_s: Any, neg_max: Any, recip: Any, rows: Any, tiles: Any
    ) -> Any:
        """qt [NQ, d, Tq] bf16 (queries transposed); kt [NKV, d, Tk] bf16 (keys transposed, Tk a
        multiple of 512); v [NKV, Tk, d] bf16; o_s [NQ, Tq, d] float32, neg_max and recip
        [NQ, 128, Tq/128] float32: attention_cte's normalised output over the state's keys and its
        softmax statistics (cache_softmax: row 128 g + p at [., p, g]); rows [Tq, 4] float32 and
        tiles [1, 2 Tq/128] int32 from attn_tables. Query head h uses key/value head
        h // (NQ / NKV). Returns [NQ, Tq, d] bf16: the attention over the state's keys and each
        row's own question's keys. With several physical cores, each takes NQ / ncores heads, or,
        when the heads don't split over them (one head per rank: the 12B at TP16, E2B and E4B at
        TP8), every head and every ncores-th query tile (attn_tables' tile_multiple)."""
        NQ, D, TQ = qt.shape
        NKV = kt.shape[0]
        TK = kt.shape[2]
        G = NQ // NKV
        DC = D // P
        NT = TQ // P
        NK = TK // KT
        VR = KT // P
        core = nl.program_id(axis=0) if ncores > 1 else 0
        if NQ % ncores == 0:  # the heads over the cores, every query tile on each
            hpc, h0 = NQ // ncores, core * (NQ // ncores)
            t_lo, t_step = 0, 1
        else:  # every head on each core, every ncores-th query tile (attn_tables' tile_multiple)
            if NT % ncores:
                raise ValueError(f"{NT} query tiles don't split over {ncores} cores")
            hpc, h0 = NQ, 0
            t_lo, t_step = core, ncores
        out = nl.ndarray((NQ, TQ, D), dtype=qt.dtype, buffer=nl.shared_hbm)
        ident = nl.shared_identity_matrix(P, dtype=nl.bfloat16)

        # shift[:, j] = -512 j: a row's key range relative to key tile j.
        shift = nl.ndarray((P, NK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=shift, pattern=[[-KT, NK]], offset=0, channel_multiplier=0)
        tab = nl.ndarray((1, 2 * NT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tab, src=tiles[0:1, 0 : 2 * NT])

        def scalar(i: int) -> Any:
            one = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=one, src=tab[0:1, i : i + 1])
            return nisa.scalar_load(one)

        # This core's query heads, grouped by their key/value head.
        groups: list[list[Any]] = []
        for h in range(h0, h0 + hpc):
            if groups and groups[-1][0] == h // G:
                groups[-1][1].append(h)
            else:
                groups.append([h // G, [h]])

        # The softmax statistics of this core's heads, every query tile at once.
        stats = []
        for x in range(hpc):
            h = h0 + x
            mx = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=mx, src=neg_max[h, 0:P, 0:NT])
            rx = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=rx, src=recip[h, 0:P, 0:NT])
            stats.append((mx, rx))

        for t in range(t_lo, NT, t_step):
            r0 = t * P
            rb = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=rb, src=rows[r0 : r0 + P, 2:4])
            for grp in groups:
                kv = grp[0]
                hs = grp[1]
                hg = len(hs)
                # Per head: q^T in d-chunks, the running max, sum and unnormalised output, from
                # attention_cte's pass over the state's keys.
                qs, m, lsum, acc = [], [], [], []
                for x in range(hg):
                    h = hs[x]
                    st = stats[h - h0]
                    qx = nl.ndarray((P, DC, P), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dst=qx,
                        src=qt.ap([[TQ, P], [P * TQ, DC], [1, P]], offset=h * D * TQ + r0),
                    )
                    mx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=mx, data=st[0][0:P, t : t + 1], op0=nl.multiply, operand0=-1.0
                    )
                    lx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=lx, data=st[1][0:P, t : t + 1])
                    ox = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ox, src=o_s[h, r0 : r0 + P, 0:D])
                    ax = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ax, data=ox, op0=nl.multiply, operand0=lx)
                    qs.append(qx)
                    m.append(mx)
                    lsum.append(lx)
                    acc.append(ax)

                def tile(
                    j: Any,
                    kv: int = kv,
                    hg: int = hg,
                    qs: Any = qs,
                    m: Any = m,
                    lsum: Any = lsum,
                    acc: Any = acc,
                    rb: Any = rb,
                ) -> None:
                    """Key tile j into this query tile's heads, masked to each row's question."""
                    j0 = j * KT
                    ks = nl.ndarray((P, DC, KT), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dst=ks,
                        src=kt.ap(
                            [[TK, P], [P * TK, DC], [1, KT]],
                            offset=kv * D * TK,
                            scalar_offset=j0,
                            indirect_dim=2,
                        ),
                    )
                    vs = nl.ndarray((P, VR, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dst=vs,
                        src=v.ap(
                            [[D, P], [P * D, VR], [1, D]],
                            offset=kv * TK * D,
                            scalar_offset=j0,
                            indirect_dim=1,
                        ),
                    )
                    sh = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=sh, src=shift[0:P, nl.ds(j, 1)])
                    bnd = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=bnd, data=rb, op0=nl.add, operand0=sh)
                    for x in range(hg):
                        sc = nl.ndarray((P, KT), dtype=nl.float32, buffer=nl.psum)
                        for c in range(DC):
                            nisa.nc_matmul(
                                dst=sc,
                                stationary=qs[x][0:P, c, 0:P],
                                moving=ks[0:P, c, 0:KT],
                                accumulate=(c > 0),
                            )
                        s = nl.ndarray((P, KT), dtype=nl.float32, buffer=nl.sbuf)
                        tmax = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(
                            dst=s,
                            on_true_tile=sc,
                            comp_op0=nl.greater_equal,
                            comp_op1=nl.less,
                            bound0=bnd[0:P, 0:1],
                            bound1=bnd[0:P, 1:2],
                            reduce_cmd=nisa.reduce_cmd.reset_reduce,
                            reduce_res=tmax,
                            reduce_op=nl.maximum,
                            range_start=0,
                            on_false_value=FMIN,
                        )
                        mn = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=mn, data1=m[x], data2=tmax, op=nl.maximum)
                        neg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=neg, data=mn, op0=nl.multiply, operand0=-1.0)
                        corr = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=corr, op=nl.exp, data=m[x], bias=neg)
                        p = nl.ndarray((P, KT), dtype=nl.bfloat16, buffer=nl.sbuf)
                        rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(
                            dst=p,
                            op=nl.exp,
                            data=s,
                            bias=neg,
                            reduce_op=nl.add,
                            reduce_res=rs,
                            reduce_cmd=nisa.reduce_cmd.reset_reduce,
                        )
                        nisa.scalar_tensor_tensor(
                            dst=lsum[x],
                            data=lsum[x],
                            op0=nl.multiply,
                            operand0=corr,
                            op1=nl.add,
                            operand1=rs,
                        )
                        nisa.tensor_copy(dst=m[x], src=mn)
                        pt = nl.ndarray((P, VR, P), dtype=nl.bfloat16, buffer=nl.sbuf)
                        for r in range(VR):
                            tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                            nisa.nc_matmul(
                                dst=tp,
                                stationary=p[0:P, r * P : (r + 1) * P],
                                moving=ident,
                                is_transpose=True,
                            )
                            nisa.tensor_copy(dst=pt[0:P, r, 0:P], src=tp)
                        pv = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
                        for r in range(VR):
                            nisa.nc_matmul(
                                dst=pv,
                                stationary=pt[0:P, r, 0:P],
                                moving=vs[0:P, r, 0:D],
                                accumulate=(r > 0),
                            )
                        nisa.scalar_tensor_tensor(
                            dst=acc[x],
                            data=acc[x],
                            op0=nl.multiply,
                            operand0=corr,
                            op1=nl.add,
                            operand1=pv,
                        )

                nl.fori_loop(scalar(2 * t), scalar(2 * t + 1), tile)
                for x in range(hg):
                    rl = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rl, data=lsum[x])
                    o = nl.ndarray((P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=o, op=nl.copy, data=acc[x], scale=rl)
                    nisa.dma_copy(dst=out[hs[x], r0 : r0 + P, 0:D], src=o)
        return out

    return strands_merge


def _kernel() -> Any:
    """The wrapped kernels, built once (outside the Dynamo trace: see neuron_moe_nki._kernels):
    nkilib's attention_cte and the merge kernel."""
    if "merge" not in _CACHE:
        from nkilib.core.attention.attention_cte import attention_cte
        from torch_neuronx.nki_hop import wrap_nki

        from .neuron_moe_nki import lnc

        _CACHE["cte"] = wrap_nki(attention_cte)
        _CACHE["merge"] = wrap_nki(_build_kernel(lnc()))
    return _CACHE["cte"], _CACHE["merge"]


def strands_attention(
    q: Any,
    k: Any,
    v: Any,
    rows: Any,
    tiles: Any,
    state_len: Any,
    row_lo: int = 0,
    state_keys: int = 0,
) -> Any:
    """Attention of the query rows q[row_lo:] under prefix_bidir: q [T, ql, d], k, v [T, kvl, d]
    (the layer's, after norms and rope); rows / tiles from attn_tables and state_len [1] float32
    (the S of the tables), as device tensors. state_keys (static): the keys that can hold the
    state ([0, state_keys); 0: all T), which attention_cte runs over, each row bounded to its own
    state's keys (rows[:, 0:2]: attention_cte's sequence-packing bounds). Returns
    [T - row_lo, ql * d] in q's dtype."""
    import torch

    from .neuron_moe_nki import lnc

    cte, merge = _kernel()
    t, ql, d = q.shape
    kvl = k.shape[1]
    n = t - row_lo
    tq = rows.shape[0]
    tk = -(-t // KT) * KT
    dev = q.device
    qt = q[row_lo:].permute(1, 2, 0)
    if tq != n:
        qt = torch.cat([qt, torch.zeros(ql, d, tq - n, dtype=q.dtype, device=dev)], dim=2)
    qt = qt.contiguous()
    kt = k.permute(1, 2, 0)
    vn = v.permute(1, 0, 2)
    if tk != t:
        kt = torch.cat([kt, torch.zeros(kvl, d, tk - t, dtype=k.dtype, device=dev)], dim=2)
        vn = torch.cat([vn, torch.zeros(kvl, tk - t, d, dtype=v.dtype, device=dev)], dim=1)
    kt, vn = kt.contiguous(), vn.contiguous()
    if state_keys:
        kc, vc = kt[:, :, :state_keys].contiguous(), vn[:, :state_keys].contiguous()
    else:
        kc, vc = kt, vn
    del state_len  # rows[:, 1] holds it (or each row's own state end, packed)
    bmin = rows[:, 0:1].reshape(1, tq, 1).expand(ql, tq, 1).contiguous()
    bmax = rows[:, 1:2].reshape(1, tq, 1).expand(ql, tq, 1).contiguous()
    import nki.language as nl

    o_s, neg_max, recip = cte[(lnc(),)](
        qt,
        kc,
        vc,
        scale=1.0,
        causal_mask=False,
        tp_q=False,
        tp_k=False,
        bound_min=bmin,
        bound_max=bmax,
        cache_softmax=True,
        out_dtype=nl.float32,
    )
    o = merge[(lnc(),)](qt, kt, vn, o_s, neg_max, recip, rows, tiles)
    return o[:, :n].permute(1, 0, 2).reshape(n, ql * d)


def reference(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, rows: np.ndarray, row_lo: int = 0
) -> np.ndarray:
    """What the kernel computes, as neuron_model._attend does it, in numpy (float32 math on the
    bf16-valued inputs, probabilities rounded to bf16): q [T, ql, d], k, v [T, kvl, d], rows from
    attn_tables. Returns [T - row_lo, ql, d] float32 (before the final bf16 cast)."""
    t, ql, d = q.shape
    g = ql // k.shape[1]
    n = t - row_lo
    key = np.arange(t)[None, :]
    r = rows[:n]
    ok = ((key >= r[:, 0:1]) & (key < r[:, 1:2])) | ((key >= r[:, 2:3]) & (key < r[:, 3:4]))
    bias = np.where(ok, 0.0, -1.0e9).astype(np.float32)
    out = np.zeros((n, ql, d), dtype=np.float32)
    for h in range(ql):
        s = q[row_lo:, h].astype(np.float32) @ k[:, h // g].astype(np.float32).T + bias
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        p = _bf16(e / e.sum(-1, keepdims=True))
        out[:, h] = p @ v[:, h // g].astype(np.float32)
    return out


def _bf16(a: np.ndarray) -> np.ndarray:
    """float32 rounded to bfloat16 (nearest even), kept as float32."""
    b = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r: np.ndarray = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return r.astype(np.uint32).view(np.float32)
