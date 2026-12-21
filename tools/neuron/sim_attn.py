"""The prefix_bidir attention (backends/neuron_attn_nki.py: nkilib attention_cte over the state's
keys, then the strands_merge kernel over each question's) on the NKI CPU simulator, against the
numpy port of neuron_model._attend, over packed layouts: one question, many short
questions, questions across key-tile boundaries, a state shorter than one tile, padding rows, the
split pass's question rows (row_lo > 0), and both layer types' head dims.

Needs `nki`, `nkilib` (the SDK's NKI Library on the path) and numpy, no torch, no NeuronCore:

  NEURON_LOGICAL_NC_CONFIG=1 python tools/neuron/sim_attn.py [case ...]   (=2: the LNC=2 kernel)
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
SRC = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "strands_decider"
    / "backends"
    / "neuron_attn_nki.py"
)


def load():
    spec = importlib.util.spec_from_file_location("neuron_attn_nki_sim", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def layout(case: str, rng: np.random.Generator) -> tuple[int, int, list[int], int]:
    """(bucket T, state S, question lengths, row_lo): joint packing unless row_lo > 0."""
    if case == "one_q":
        return 1024, 900, [40], 0
    if case == "no_q":  # state only (state rows; padding)
        return 512, 400, [], 0
    if case == "thirty_q":
        return 2304, 1100, [int(x) for x in rng.integers(15, 45, 30)], 0
    if case == "long_q":  # questions across tile boundaries, one longer than a tile
        return 2560, 300, [700, 30, 600, 5], 0
    if case == "tiny_state":
        return 512, 3, [10, 200, 1], 0
    if (
        case == "split"
    ):  # the split pass: rows = the question bucket after a 1,024-token state bucket
        return 1024 + 512, 700, [100, 60, 33], 1024
    if case == "big":
        return 4096, 2500, [int(x) for x in rng.integers(20, 60, 30)], 0
    raise ValueError(case)


def run(mod, case: str, d: int, ql: int, kvl: int, tile_multiple: int = 1) -> bool:
    import nki

    rng = np.random.default_rng(zlib.crc32(f"{case}{d}".encode()))
    t, s, qlens, row_lo = layout(case, rng)
    # Question tokens follow the state (or the state bucket, in the split pass).
    base = row_lo if row_lo else s
    spans, off = [], base
    for n in qlens:
        spans.append((off - row_lo, off + n - row_lo, off))
        off += n
    assert off <= t, (case, off, t)
    rows, tiles = mod.attn_tables(t - row_lo, s, spans, tile_multiple=tile_multiple)
    bf = mod._bf16  # noqa: SLF001
    q = bf(rng.standard_normal((t, ql, d)).astype(np.float32))
    k = bf(rng.standard_normal((t, kvl, d)).astype(np.float32) * (2.0 / np.sqrt(d)))
    v = bf(rng.standard_normal((t, kvl, d)).astype(np.float32))
    want = mod.reference(q, k, v, rows, row_lo)

    import ml_dtypes
    import nki.language as nl
    from nkilib.core.attention.attention_cte import attention_cte

    b16 = ml_dtypes.bfloat16
    ncores = int(os.environ["NEURON_LOGICAL_NC_CONFIG"])
    tq = rows.shape[0]
    tk = -(-t // mod.KT) * mod.KT
    qt = np.zeros((ql, d, tq), np.float32)
    qt[:, :, : t - row_lo] = q[row_lo:].transpose(1, 2, 0)
    kt = np.zeros((kvl, d, tk), np.float32)
    kt[:, :, :t] = k.transpose(1, 2, 0)
    vn = np.zeros((kvl, tk, d), np.float32)
    vn[:, :t] = v.transpose(1, 0, 2)
    sk = (
        row_lo if row_lo else tk
    )  # the keys attention_cte runs over (the split pass: the state bucket)
    bmin = np.zeros((ql, tq, 1), np.float32)
    bmax = np.full((ql, tq, 1), float(s), np.float32)
    t0 = time.time()
    o_s, neg_max, recip = nki.simulate(attention_cte)(
        qt.astype(b16),
        kt[:, :, :sk].astype(b16),
        vn[:, :sk].astype(b16),
        scale=1.0,
        causal_mask=False,
        tp_q=False,
        tp_k=False,
        bound_min=bmin,
        bound_max=bmax,
        cache_softmax=True,
        out_dtype=nl.float32,
    )
    merge = mod._build_kernel(ncores)  # noqa: SLF001
    got = nki.simulate(merge)(
        qt.astype(b16),
        kt.astype(b16),
        vn.astype(b16),
        np.asarray(o_s, np.float32),
        np.asarray(neg_max, np.float32),
        np.asarray(recip, np.float32),
        rows,
        tiles,
    )
    got = np.asarray(got, dtype=np.float32)[:, : t - row_lo].transpose(1, 0, 2)
    n = t - row_lo
    # Per query tile error, so a structured failure (a band of wrong tiles) shows.
    err = np.abs(got - want).max(axis=(1, 2))
    per_tile = [float(err[i : i + 128].max()) for i in range(0, n, 128)]
    worst = max(per_tile)
    cos = float((got * want).sum() / (np.linalg.norm(got) * np.linalg.norm(want) + 1e-30))
    ok = bool(np.isfinite(got).all() and worst < 3e-2 and cos > 0.9999)
    print(
        f"{case:10s} d {d} heads {ql}/{kvl} tiles x{tile_multiple} T {t} S {s} q {len(qlens)} question tiles"
        f" {[int(tiles[0, 2 * i + 1] - tiles[0, 2 * i]) for i in range(tq // 128)]}"
        f" max|err| {worst:.2e} cos {cos:.6f} {'ok' if ok else 'FAIL'} ({time.time() - t0:.1f} s)",
        flush=True,
    )
    if not ok:
        print("  per-tile max|err|:", " ".join(f"{e:.1e}" for e in per_tile))
    return ok


if __name__ == "__main__":
    mod = load()
    cases = sys.argv[1:] or ["one_q", "no_q", "thirty_q", "long_q", "tiny_state", "split"]
    ncores = int(os.environ["NEURON_LOGICAL_NC_CONFIG"])
    ok = []
    for c in cases:
        # sliding layers: d 256, 2 query heads per kv head; full layers: d 512, every query head on one kv head
        ok.append(run(mod, c, 256, 2 * ncores, ncores))
        ok.append(run(mod, c, 512, 2 * ncores, 1))
        # one query head per rank (the 12B at TP16, E2B / E4B at TP8): at LNC=2 the query tiles,
        # not the heads, split over the physical cores
        ok.append(run(mod, c, 256, 1, 1, tile_multiple=ncores))
        ok.append(run(mod, c, 512, 1, 1, tile_multiple=ncores))
    sys.exit(0 if all(ok) else 1)
