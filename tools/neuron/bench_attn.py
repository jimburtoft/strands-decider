"""Microbenchmark on one NeuronCore: the prefix_bidir attention in NKI (backends/neuron_attn_nki.py)
against the joint pass's torch attention (neuron_model: the [T, T] mask from qid and `_attend`), both
under torch.compile(backend="neuron"), at one rank's head shapes, with their outputs compared.

  NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=1 python tools/neuron/bench_attn.py --heads 2,1,2,1 --out a.json

--heads: sliding layer q,kv heads then the full layer's (TP8: 2,1,2,1; TP4: 4,2,4,1).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import numpy as np

LAYOUTS = {
    # name: (bucket T, state S, question lengths) -- joint packing
    "1q_1k": (1024, 960, [37]),
    "1q_256": (256, 220, [30]),
    "1q_1536": (1536, 1480, [40]),
    "1q_2048": (2048, 1990, [40]),
    "1q_3072": (3072, 3000, [50]),
    "5q_1280": (1280, 760, [100] * 5),
    "30q_1792": (1792, 300, [48] * 30),
    "30q_1k_state": (2560, 1024, [51] * 30),
    "30q_jev_3k": (3328, 1700, [52] * 30),
    "30q_jev_6k": (6400, 4096, [70] * 30),
    "30q_7936": (7936, 6200, [56] * 30),
}


def main() -> None:
    import torch
    import torch_neuronx  # noqa: F401

    from strands_decider.backends import neuron_attn_nki as na
    from strands_decider.backends.neuron_model import NEG, STATE, _attend

    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default="2,1,2,1")
    ap.add_argument("--layouts", default=",".join(LAYOUTS))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out")
    ap.add_argument(
        "--cte", action="store_true", help="also time nkilib attention_cte (dense, bounded)"
    )
    args = ap.parse_args()
    hs = [int(x) for x in args.heads.split(",")]
    dev = torch.device("neuron", 0)
    torch._dynamo.config.cache_size_limit = 1024  # noqa: SLF001
    torch._dynamo.config.accumulated_cache_size_limit = 4096  # noqa: SLF001
    na._kernel()  # noqa: SLF001  (wrapped outside the trace)

    def ref(q: Any, k: Any, v: Any, qid: Any) -> Any:
        t, ql, hd = q.shape
        kvl = k.shape[1]
        g = ql // kvl
        qq = q.permute(1, 0, 2).reshape(kvl, g, t, hd).reshape(kvl, g * t, hd)
        kk, vv = k.permute(1, 0, 2), v.permute(1, 0, 2)
        allowed = (qid[None, :] == STATE) | ((qid[:, None] == qid[None, :]) & (qid[None, :] >= 0))
        zero = torch.zeros((), dtype=torch.float32, device=q.device)
        neg = torch.full((), NEG, dtype=torch.float32, device=q.device)
        bias = torch.where(allowed, zero, neg)[None].expand(g, -1, -1).reshape(g * t, t)
        o = _attend(qq, kk, vv, bias).reshape(kvl, g, t, hd).reshape(ql, t, hd)
        return o.permute(1, 0, 2).reshape(t, ql * hd)

    def nki(q: Any, k: Any, v: Any, rows: Any, tiles: Any, smax: Any) -> Any:
        return na.strands_attention(q, k, v, rows, tiles, smax)

    from strands_decider.backends.neuron_model import _nki_attention

    _nki_attention()

    def cte(q: Any, k: Any, v: Any, smax: Any) -> Any:
        # nkilib attention_cte over all T rows and keys, each row bounded to the state [0, S):
        # the timing of a tuned dense flash kernel at this shape (question rows not exact).
        from strands_decider.backends.neuron_moe_nki import lnc

        t, ql, hd = q.shape
        bmin = torch.zeros(ql, t, 1, dtype=torch.float32, device=q.device)
        bmax = smax.reshape(1, 1, 1).expand(ql, t, 1).contiguous()
        o = _nki_attention()[(lnc(),)](
            q.permute(1, 0, 2).contiguous(),
            k.permute(1, 0, 2).contiguous(),
            v.permute(1, 0, 2).contiguous(),
            scale=1.0,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bmin,
            bound_max=bmax,
        )
        return o.permute(1, 0, 2).reshape(t, ql * hd)

    f_cte = torch.compile(cte, backend="neuron", fullgraph=True, dynamic=False)
    f_ref = torch.compile(ref, backend="neuron", fullgraph=True, dynamic=False)
    f_nki = torch.compile(nki, backend="neuron", fullgraph=True, dynamic=False)
    res = []
    for name in args.layouts.split(","):
        t, s, qlens = LAYOUTS[name]
        qid = np.full(t, -1, np.int32)
        qid[:s] = STATE
        spans, off = [], s
        for i, n in enumerate(qlens):
            qid[off : off + n] = i
            spans.append((off, off + n, off))
            off += n
        rows, tiles = na.attn_tables(t, s, spans)
        for kind, (ql, kvl, hd) in (
            ("sliding", (hs[0], hs[1], 256)),
            ("full", (hs[2], hs[3], 512)),
        ):
            gen = torch.Generator().manual_seed(t + hd)
            q = torch.randn(t, ql, hd, generator=gen).to(torch.bfloat16)
            k = (torch.randn(t, kvl, hd, generator=gen) * (2.0 / hd**0.5)).to(torch.bfloat16)
            v = torch.randn(t, kvl, hd, generator=gen).to(torch.bfloat16)
            dq, dk, dv = q.to(dev), k.to(dev), v.to(dev)
            dqid = torch.from_numpy(qid).to(dev)
            drows, dtiles = torch.from_numpy(rows).to(dev), torch.from_numpy(tiles).to(dev)
            row = {
                "layout": name,
                "layer": kind,
                "T": t,
                "S": s,
                "questions": len(qlens),
                "heads": [ql, kvl, hd],
            }
            dsmax = torch.tensor([float(s)], device=dev)
            runs = [
                ("torch", f_ref, (dq, dk, dv, dqid)),
                ("nki", f_nki, (dq, dk, dv, drows, dtiles, dsmax)),
            ]
            if args.cte:
                runs.append(("cte", f_cte, (dq, dk, dv, dsmax)))
            for label, fn, a in runs:
                t0 = time.time()
                o = fn(*a)
                torch.neuron.synchronize()
                row[f"{label}_first_s"] = round(time.time() - t0, 1)
                ts = []
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    o = fn(*a)
                    torch.neuron.synchronize()
                    ts.append((time.perf_counter() - t0) * 1e3)
                row[f"{label}_ms"] = round(statistics.median(ts), 3)
                row[f"{label}_out"] = o.float().cpu()
            want = torch.from_numpy(
                na.reference(q.float().numpy(), k.float().numpy(), v.float().numpy(), rows)
            ).reshape(t, -1)
            for label in [r[0] for r in runs]:
                o = row.pop(f"{label}_out")
                if label == "cte":
                    o, w = o[:s], want[:s]  # its state rows only
                else:
                    w = want
                d = (o - w).abs()
                row[f"{label}_maxerr"] = float(d.max())
                row[f"{label}_cos"] = float((o * w).sum() / (o.norm() * w.norm()))
            row["speedup"] = round(row["torch_ms"] / row["nki_ms"], 2)
            print(json.dumps(row), flush=True)
            res.append(row)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
