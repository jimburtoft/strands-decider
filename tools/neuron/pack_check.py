"""Cross-request packing must not change answers: the checkpoint's golden text lines (up to
--max-prompt tokens) through the Neuron backend's forward_many, K requests per call (packed in
shared passes, STRANDS_NEURON_MAX_REQUESTS_PER_PASS), and each request alone; per-question
probabilities packed vs alone (max and mean |dp|, top-1 agreement), and both against the golden
probabilities under tests/core_conformance.py's rule.

  STRANDS_NEURON_MAX_REQUESTS_PER_PASS=8 python tools/neuron/pack_check.py --out pack.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from core_conformance import agreement, read_golden_vectors

from strands_decider.core import Request, question_probabilities, render
from strands_decider.decision import load_decision_engine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("WEIGHTS"))
    ap.add_argument("--max-prompt", type=int, default=8192)
    ap.add_argument("--group", type=int, default=0, help="requests per call (default: K)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--typed",
        help="the Typed Decisions dataset directory: its test cases instead of the golden lines "
        "(packed vs alone only; parity.py typed scores them against a reference)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    engine = load_decision_engine(args.checkpoint, device="neuron")
    backend, config = engine.backend, engine.config
    k = args.group or backend.max_requests_per_pass
    lines = []
    if args.typed:
        import pandas as pd

        ds = pd.read_parquet(next((Path(args.typed) / "all").glob("test-*.parquet")))
        golden = None  # parity.py typed scores Typed against its reference
        for row in ds.itertuples(index=False):
            req = {"state": json.loads(row.state), "questions": json.loads(row.questions)}
            r = render(Request.model_validate(req), engine.tokenizer)
            line = {
                "request": req,
                "state_ids": list(r.state_ids),
                "questions": {
                    q: {"question_ids": list(x.question_ids)} for q, x in r.questions.items()
                },
            }
            n = len(line["state_ids"]) + sum(len(q.question_ids) for q in r.questions.values())
            lines.append((n, row.id, line))
    else:
        path = Path(args.checkpoint) / "golden_vectors.jsonl"
        golden = read_golden_vectors(path)
        for number, raw in enumerate(open(path, encoding="utf-8")):
            if not raw.strip():
                continue
            line = json.loads(raw)
            n = len(line["state_ids"]) + max(
                len(q["question_ids"]) for q in line["questions"].values()
            )
            if not line["images"] and n <= args.max_prompt:
                lines.append((n, number, line))
    # Short lines first, so that neighbours of similar size pack together (as a burst would).
    lines = [(number, line) for _, number, line in sorted(lines, key=lambda x: x[0])]
    if args.limit:
        lines = lines[: args.limit]
    rendered = {
        n: render(Request.model_validate(ln["request"]), engine.tokenizer) for n, ln in lines
    }
    reqs = [
        (ln["state_ids"], [ln["questions"][q]["question_ids"] for q in ln["questions"]])
        for _, ln in lines
    ]
    weight = None if backend.applies_readout else engine.weight

    def probs(rows_by_line):
        out = {}
        for (number, ln), rows in zip(lines, rows_by_line, strict=True):
            p = question_probabilities(rows, config, rendered[number], weight=weight)
            for name in ln["questions"]:
                out[(number, name)] = p[name].tolist()
        return out

    t = time.time()
    alone = probs([backend.forward_many([r])[0] for r in reqs])
    t_alone = time.time() - t
    from strands_decider.backends.neuron import pack_joint, pack_many, pass_groups

    def hidden(rows):
        return backend.readout(rows) if backend.applies_readout else rows

    # The passes forward_many makes of each group of k requests, run packed and, as the control,
    # each request alone in its packed pass's bucket (the same graph: only the packing differs).
    packed_rows: list = [None] * len(reqs)
    same_rows: list = [None] * len(reqs)
    n_pass = n_req = 0
    t = time.time()
    for i in range(0, len(reqs), k):
        chunk = list(range(i, min(i + k, len(reqs))))
        ok = [j for j in chunk if backend._packable(*reqs[j])]  # noqa: SLF001
        for j in chunk:
            if j not in ok:
                packed_rows[j] = same_rows[j] = backend.forward_many([reqs[j]])[0]
        sizes = [(len(reqs[j][0]) + sum(map(len, reqs[j][1])), len(reqs[j][1])) for j in ok]
        for grp in pass_groups(
            sizes, backend.max_requests_per_pass, backend.pack_max_tokens, backend.row_buckets[-1]
        ):
            idx = [ok[g] for g in grp]
            batch = pack_many(
                [reqs[j] for j in idx],
                pad_id=backend.pad_id,
                token_buckets=backend.token_buckets,
                row_buckets=backend.row_buckets,
            )
            tb = int(batch["question_bucket"])
            with backend._lock:  # noqa: SLF001
                rows, _ = backend._run_packed([reqs[j] for j in idx])  # noqa: SLF001
                for j, r in zip(idx, rows, strict=True):
                    packed_rows[j] = hidden(r)
                    one = pack_joint(*reqs[j], pad_id=backend.pad_id, token_buckets=(tb,))
                    one["rows"] = np.resize(one["rows"], len(batch["rows"]))
                    o, _ = backend._run(one)  # noqa: SLF001
                    same_rows[j] = hidden(np.asarray(o[: len(reqs[j][1])], dtype=np.float32))
            n_pass += 1
            n_req += len(idx)
    t_packed = time.time() - t
    packed, same = probs(packed_rows), probs(same_rows)
    stats = {"passes": n_pass, "requests": n_req}
    ref = {key: golden[key] for key in alone} if golden is not None else None
    top = lambda r: int(np.argmax(r))  # noqa: E731

    def margin(r: list) -> float:
        s_ = sorted(r, reverse=True)
        return s_[0] - s_[1] if len(s_) > 1 else 1.0

    def diff(a: dict, b: dict) -> dict:
        dps = [max(abs(x - y) for x, y in zip(a[q], b[q], strict=True)) for q in a]
        flips = [q for q in a if top(a[q]) != top(b[q])]
        return {
            "flips": len(flips),
            # How close to a tie each flipped question was (b's top-2 margin): a near-tie flip is
            # rounding, a wide-margin one would be a real change.
            "flip_margin_max": max((margin(b[q]) for q in flips), default=0.0),
            "max_abs_dp": max(dps),
            "mean_abs_dp": float(np.mean(dps)),
            "p99_abs_dp": float(np.quantile(dps, 0.99)),
            "top1_agree": float(np.mean([top(a[q]) == top(b[q]) for q in a])),
            "identical": float(np.mean([d == 0.0 for d in dps])),
        }

    out = {
        "lines": len(lines),
        "questions": len(alone),
        "k": k,
        "packed_passes": stats,
        # Packing itself: the same graph, the request alone vs with others.
        "packed_vs_alone_same_bucket": diff(packed, same),
        # The bucket change alone (a larger graph than the request's own).
        "alone_same_bucket_vs_alone": diff(same, alone),
        "packed_vs_alone": diff(packed, alone),
        "seconds": {"alone": t_alone, "packed": t_packed},
        "backend": backend.describe(),
    }
    if ref is not None:
        for name, ours in (("alone", alone), ("packed", packed), ("alone_same_bucket", same)):
            a = agreement(ours, ref)
            out[f"{name}_vs_golden"] = vars(a) | {"conforms": a.conforms()}
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "backend"}, indent=1, default=str))
    json.dump(out, open(args.out, "w"), indent=1, default=str)
    backend.close()


if __name__ == "__main__":
    main()
