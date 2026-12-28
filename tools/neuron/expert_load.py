"""Each MoE layer's per-expert share of routed tokens, from real traffic, for STRANDS_NEURON_EXPERT_LOAD.

Runs the Neuron backend's decoder (neuron_model.Rank) on the host CPU, in bfloat16, over the requests'
joint passes (packed as the backend packs them), and counts each layer's top-k expert ids per token. The
experts themselves run only on their own tokens, so a 6K-token pass takes ~1-2 minutes on a large host.

  python tools/neuron/expert_load.py CHECKPOINT REQUESTS.jsonl OUT.json [--passes 48] [--threads 32]

REQUESTS.jsonl: one decision request per line ({"state": ..., "questions": {...}}), such as a Typed
Decisions training split; use traffic the server will see, and not the requests you evaluate on.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch

import strands_decider.backends.neuron_model as nm
from strands_decider.backends.neuron import (
    ROW_BUCKETS,
    TOKEN_BUCKETS_FINE,
    pack_many,
    pass_groups,
)
from strands_decider.core import Request, load_tokenizer, render

_rms = nm._rms  # noqa: SLF001  (the decoder's own RMSNorm)


def _counting_ffn(counts: list[np.ndarray]):
    def ffn(
        h, w_gu, w_down, ln_pre_ff, ln_post_ff, moe_w, eps, reduce, gather, top_k, routed_min=0
    ):
        r_proj, r_scale, r_pes, e_gu, e_down, ln_1, ln_2, ln_pre_2, _ = moe_w
        d = h.shape[-1]
        r = _rms(h.float(), None, eps) * r_scale.float() * (d**-0.5)
        probs = torch.softmax(torch.matmul(r, r_proj.float()), dim=-1)
        top_w, top_i = torch.topk(probs, k=top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True) * r_pes.float()[top_i]
        counts.append(np.bincount(top_i.flatten().numpy(), minlength=r_proj.shape[1]))
        x1, x2 = _rms(h, ln_pre_ff, eps), _rms(h, ln_pre_2, eps)
        gu = torch.matmul(x1, w_gu)
        n = gu.shape[-1] // 2
        m1 = torch.matmul(
            torch.nn.functional.gelu(gu[:, :n], approximate="tanh") * gu[:, n:], w_down
        )
        y = torch.zeros(h.shape[0], d, dtype=torch.float32)
        i2 = e_gu.shape[2]
        for e in torch.unique(top_i).tolist():
            tok, kk = (top_i == e).nonzero(as_tuple=True)
            g = torch.matmul(x2[tok], e_gu[:, e])
            a = torch.nn.functional.gelu(g[:, : i2 // 2], approximate="tanh") * g[:, i2 // 2 :]
            y.index_add_(
                0, tok, torch.matmul(a.to(h.dtype), e_down[e]).float() * top_w[tok, kk, None]
            )
        out = torch.cat([m1, y.to(h.dtype)], dim=-1)
        return _rms(_rms(out[:, :d], ln_1, eps) + _rms(out[:, d:], ln_2, eps), ln_post_ff, eps)

    return ffn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("requests")
    ap.add_argument("out")
    ap.add_argument(
        "--passes", type=int, default=48, help="packed passes to route (8 requests each)"
    )
    ap.add_argument("--budget", type=int, default=8192, help="a pass's token budget")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    tok = load_tokenizer(a.checkpoint)
    reqs = []
    with open(a.requests, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                b = json.loads(line)
                r = render(
                    Request.model_validate({"state": b["state"], "questions": b["questions"]}), tok
                )
                reqs.append(
                    (list(r.state_ids), [list(q.question_ids) for q in r.questions.values()])
                )
    random.Random(a.seed).shuffle(reqs)
    sizes = [(len(s) + sum(map(len, q)), len(q)) for s, q in reqs]
    groups = pass_groups(sizes, 8, a.budget, ROW_BUCKETS[-1])[: a.passes]
    counts: list[np.ndarray] = []
    nm._ffn_moe = _counting_ffn(counts)  # noqa: SLF001  (count the routing, then run the layer)
    rank = nm.Rank(a.checkpoint, 1, 0, {"device": "cpu", "dtype": "bfloat16", "compile": False})
    layers = len(rank.layer_types)
    total = None
    t0 = time.time()
    for i, g in enumerate(groups):
        batch = pack_many(
            [reqs[j] for j in g],
            pad_id=int(rank.text.pad_token_id),
            token_buckets=TOKEN_BUCKETS_FINE,
            row_buckets=ROW_BUCKETS,
        )
        counts.clear()
        with torch.inference_mode():
            rank.forward(batch)
        c = np.stack(counts)
        total = c if total is None else total + c
        print(
            f"pass {i + 1}/{len(groups)}: {len(batch['ids'])} tokens, {time.time() - t0:.0f} s",
            flush=True,
        )
    assert total is not None and len(total) == layers
    share = total / total.sum(1, keepdims=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": a.checkpoint,
                "requests": a.requests,
                "passes": len(groups),
                "load": [[round(float(x), 6) for x in row] for row in share],
            },
            f,
        )


if __name__ == "__main__":
    main()
