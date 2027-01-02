"""The Neuron backend: model checkpoints on AWS Trainium2 through TorchNeuron, text only.

The model is split over `tp` NeuronCores by tensor parallelism, one worker process per core
(`neuron_model.py`). This process renders nothing and touches no device: `forward` packs the
state and its questions into one prompt, pads it into a bucket, sends it to every rank, and
returns rank 0's rows. Each question attends to the state and to itself only, so its row is
what it would be alone (the `Backend` contract); the state is encoded once per pass.
"""

from __future__ import annotations

import contextlib
import json
import logging
import operator
import os
import shutil
import tempfile
import threading
import time
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..core import NO_VISION, RenderedImage
from ..refusals import EngineBusy

logger = logging.getLogger(__name__)

# After a rank's error, how long the backend waits for the next rank to leave the request: this, or
# as long as the ranks have taken so far if that is longer (they may compile before they fail).
SYNC_S = 60.0
STOP_S = 30.0  # close(): how long the ranks have to stop by themselves
KILL_S = 10.0  # and to end after SIGTERM, and after SIGKILL

# The split pass's buckets (states longer than joint_max): state tokens, question tokens (all
# of a pass's questions, packed) and questions.
STATE_BUCKETS = (
    128,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    5120,
    6144,
    7168,
    8192,
    10240,
    12288,
    14336,
    16384,
    20480,
    24576,
    32768,
)
QUESTION_BUCKETS = (64, 128, 256, 384, 512, 640, 768, 1024, 1536, 2048, 3072, 4096)
ROW_BUCKETS = (8, 32, 128)
_DEFAULT_TP = 16
# glibc's mmap threshold in each rank (STRANDS_NEURON_MMAP_THRESHOLD; neuron_model._host_malloc).
# E4B, 4 cores, LNC=2, packing off, JevBench 1 then 30 questions then Typed Decisions: 17.9 GB of
# host memory per rank with glibc's default, 8.2 GB with this; requests per second unchanged.
MMAP_THRESHOLD = 1 << 20
# The values glibc's mallopt(M_MMAP_THRESHOLD) takes (0 here: leave glibc's default).
MMAP_THRESHOLD_RANGE = (4 << 10, 32 << 20)


def mmap_threshold(value: int | str) -> int:
    """STRANDS_NEURON_MMAP_THRESHOLD's value, checked: 0, or 4 KiB to 32 MiB in bytes. glibc
    refuses a larger one without a message, and ctypes would wrap 2^32 to 0."""
    try:
        n = int(value)
    except ValueError:
        raise ValueError(
            f"STRANDS_NEURON_MMAP_THRESHOLD must be an integer, got {value!r}"
        ) from None
    lo, hi = MMAP_THRESHOLD_RANGE
    if n != 0 and not lo <= n <= hi:
        raise ValueError(
            f"STRANDS_NEURON_MMAP_THRESHOLD must be 0 (glibc's default) or {lo} to {hi} bytes"
            f" (4 KiB to 32 MiB), got {n}"
        )
    return n


# Tensor-parallel ranks from which a mixture of experts keeps the dense-masked experts whatever
# STRANDS_NEURON_MOE_ROUTED says (STRANDS_NEURON_MOE_ROUTED_MAX_WORLD); 0: no such limit. Since the
# routed kernel pipelines its chunks, it wins at 64 ranks too from 1,024 tokens (docs/inference.md).
ROUTED_MAX_WORLD = 0
# Split experts (STRANDS_NEURON_EXPERT_SPLIT) on passes from this many tokens; shorter passes run
# each expert whole (1 x 64: the split's extra slots cost more than the balance gains there).
EXPERT_SPLIT_MIN = 2048
CC_FLAGS = "--tensorizer-options='--enable-ccop-compute-overlap --cc-pipeline-tiling-factor=2'"
# ...with the new code generator: COMPILER_FLAGS' value.
CC_FLAGS_NEW = "--disable-legacy-codegen " + CC_FLAGS


# Defaults that are on only for the checkpoints they were measured on, by the base model their
# decision_config.json names (provenance.base_model): each was A/B'd on these on trn2 and kept
# where it measured neutral or better with conformance passing (docs/inference.md). Any other
# checkpoint gets the old behaviour unless its variable turns the feature on.
_26B, _31B = "google/gemma-4-26B-A4B-it", "google/gemma-4-31B-it"
_E2B, _E4B, _12B = "google/gemma-4-E2B-it", "google/gemma-4-E4B-it", "google/gemma-4-12B-it"
MEASURED: dict[str, tuple[str, ...]] = {
    "nki_joint": (_26B, _31B, _E2B, _E4B, _12B),
    "packing": (_26B, _31B, _E2B, _E4B, _12B),
    "vision": (_26B, _31B, _E2B, _E4B, _12B),
    # more ranks than query heads (16 on the 26B-A4B): 1 x 64 and 1 x 32 at LNC=2
    "attn_row_split": (_26B,),
    # a mixture of experts: 1 x 64, 1 x 32, 1 x 16 at LNC=2 and 16 x 8 at LNC=1
    "moe_gather_once": (_26B,),
}


# The smallest pass, in tokens, that takes NKI joint attention by default
# (STRANDS_NEURON_NKI_JOINT_MIN), for checkpoints where the backend's own default (2,048 at LNC=1,
# 3,072 at LNC=2) measured worse than PyTorch's attention on the passes just above it, at every
# layout. Like MEASURED (and PACK_MAX_TOKENS), by base model. E2B, E4B and the 12B (one or two
# query heads per core): with the kernel from 3,072 tokens, packed Typed Decisions at 8 clients
# lost 13-27 %; from 4,352 they are neutral and JevBench 30 questions gain 9-22 %
# (docs/inference.md).
NKI_JOINT_MIN: dict[str, int] = {_E2B: 4352, _E4B: 4352, _12B: 4352}

# Where a checkpoint measured differently at LNC=1, its threshold there, by base model; it wins over
# NKI_JOINT_MIN at that LNC, and 0 turns the kernel off by default. E2B on one trn2 device at LNC=1
# (TP8, fine buckets, packing and vision on, same session), kernel from 2,048 tokens / off:
# Typed Decisions at 8 clients 77.7 / 88.7 req/s, JevBench 30 questions 13.8 / 14.3, one question
# at 8 clients 97.2 / 98.0. The kernel didn't win there from the backend's own LNC=1 threshold,
# and 4,352 wasn't measured at that layout, so it is off. E4B at LNC=1 has no on/off comparison
# and the 12B at LNC=1 measured 4,352 at least as fast as off, so both keep NKI_JOINT_MIN. The
# rank resolves the LNC (after torch-neuronx has set it). STRANDS_NEURON_NKI_JOINT_MIN, or
# STRANDS_NEURON_NKI_JOINT set either way, wins.
NKI_JOINT_MIN_BY_LNC: dict[int, dict[str, int]] = {1: {_E2B: 0}}

# The same threshold, but only where a rank's query heads don't split over the physical cores and
# the kernel splits its query tiles instead (one head per rank at LNC=2: the 26B-A4B at 16, 32 and
# 64 cores, the 31B at 32); elsewhere the backend's own default stays. At those layouts, from 3,072
# tokens packed Typed Decisions lost 6-7 % on the 26B-A4B at 8 clients against PyTorch's attention;
# from 4,352 they are unchanged and JevBench 30 questions gain 6-12 % over 3,072. Where the heads
# divide, the default measured as well or better (the 26B-A4B on one device at LNC=1, packed Typed
# 17.5 req/s against 16.2 from 4,352), so it isn't moved there. STRANDS_NEURON_NKI_JOINT_MIN wins
# over both tables.
# Keying on the base model (here, in MEASURED and in PACK_MAX_TOKENS) means a fine-tune of one of
# these checkpoints gets their defaults too.
NKI_JOINT_MIN_TILE_SPLIT: dict[str, int] = {
    "google/gemma-4-26B-A4B-it": 4352,
    "google/gemma-4-31B-it": 4352,
}


# The packed pass's token budget (STRANDS_NEURON_PACK_MAX_TOKENS) where 4,096 measured worse
# than 2,048: a dense model whose pass time grows quickly with tokens (the 31B on one device lost
# 6-20 % on Typed Decisions at 8 clients packing into 4,096-token buckets; at 2,048 it is
# neutral or better at every layout measured).
# The 12B at 4 cores the same: Typed Decisions at 8 clients 13.3 packed into 4,096 vs 14.1 off,
# 14.4 at 2,048.
PACK_MAX_TOKENS: dict[str, int] = {_31B: 2048, _12B: 2048, _26B: 8192}

# The state-key ladder by default (STRANDS_NEURON_NKI_STATE_KEYS), by (LNC, TP) and base model. A
# packed pass lays out its requests' states first, and NKI joint attention's attention_cte runs
# over the smallest step that holds them instead of every key of the pass; each step is its own
# graphs per bucket, one per layer (neuron_model.Rank._state_cap). JevBench 30-question requests
# have a median state of 43 tokens in passes of 2-8K. The 26B-A4B at 8 cores, LNC=1 (routed 512,
# fine buckets, Typed-train placement), one copy, same session, requests per second, control /
# 512,4096 / control: 30 questions at 4 clients 4.82 / 5.29 / 4.82, at 8 4.80 / 5.29 / 4.78,
# one question at 8 clients 28.45 / 28.73 / 28.08, Typed Decisions at 8 clients 22.86 / 23.92 /
# 22.45. More steps don't fit a core's device memory with every bucket warmed (512,1024,2048,4096
# runs out from the 6,400-token bucket at three layers per graph, and by 8,192 at one).
# The 31B at 16 copies of 4 cores (LNC=2, MLP kernel) on a trn2.48xlarge, requests per second at
# the plateau, control / 512,4096: 30 questions 15.08 / 15.99, one question 117.8 / 117.4, Typed
# Decisions 82.4 / 82.4; the 12B at 32 copies of 2 cores (fine buckets, MLP kernel): 41.4 / 42.3,
# 331.9 / 326.6, 217.9 / 218.2. E2B and E4B at 4 cores lost 1-3 % with it (over the compiler
# flags), so they keep none.
NKI_STATE_KEYS: dict[tuple[int, int], dict[str, tuple[int, ...]]] = {
    (1, 8): {_26B: (512, 4096)},
    (2, 4): {_31B: (512, 4096)},
    (2, 2): {_12B: (512, 4096)},
}

# neuronx-cc flags a checkpoint's graphs compile with when NEURON_CC_FLAGS is unset (and
# STRANDS_NEURON_CC_FLAGS doesn't say otherwise), by base model: the new code generator and the
# collective/compute overlap (CC_FLAGS). The 26B-A4B at 16 copies of 8 NeuronCores (LNC=1, routed
# 512, fine buckets, a trn2.48xlarge): JevBench 1 question 414 against 381 requests per second,
# 30 questions 60.0 against 54.5, Typed Decisions 308 against 277; one copy of 64 cores (LNC=2):
# 30 questions 117 ms at the median against 120 (docs/inference.md). E2B and E4B at 16 copies of 4
# cores (LNC=2, default buckets): JevBench 30 questions 360.8 against 325.7 and 156.6 against
# 143.2, one question 1,838 against 1,838 and 1,039 against 996, Typed Decisions 1,641 against
# 1,600 and 795 against 776. The 12B (two cores) and the 31B (four) lost 2-9 % with them, and
# with the overlap alone; the new code generator alone was neutral there, so they keep none.
COMPILER_FLAGS: dict[str, str] = {
    _26B: CC_FLAGS_NEW,
    _E2B: CC_FLAGS_NEW,
    _E4B: CC_FLAGS_NEW,
}

# Where a checkpoint measured differently at an LNC, its flags there ("" for none), by LNC and base
# model; they win over COMPILER_FLAGS at that LNC (read from NEURON_LOGICAL_NC_CONFIG, 2 when unset,
# as for the state-key ladder). E2B at 8 cores, LNC=1, one copy, requests per second, none against
# COMPILER_FLAGS: JevBench 30 questions at 4 clients 17.7-17.8 against 13.9 (the 95th percentile
# at one client 161 against 360 ms), one question and Typed Decisions at 8 clients within 3 %. E4B at
# LNC=1 gained with them (30 questions 8.5 against 9.1), so it keeps them.
COMPILER_FLAGS_BY_LNC: dict[int, dict[str, str]] = {1: {_E2B: ""}}


def read_expert_load(path: str) -> list[list[float]]:
    """An expert-load file: {"load": [[share of each expert] per MoE layer]}, written by
    tools/neuron/expert_load.py from the routing of real traffic."""
    with open(path, encoding="utf-8") as f:
        load = json.load(f)["load"]
    if not load or not all(isinstance(r, list) and r for r in load):
        raise ValueError(f"{path}: 'load' must be a list of per-layer lists of expert shares")
    return [[float(x) for x in r] for r in load]


def base_model(path: str) -> str | None:
    """The base model the checkpoint at `path` names in decision_config.json, or None."""
    from ..core import DecisionConfig

    try:
        return DecisionConfig.load(path).provenance.base_model
    except (OSError, ValueError):
        return None


def measured_default(path: str, feature: str) -> bool:
    """Whether `feature` (a MEASURED key) is on by default for the checkpoint at `path`."""
    return base_model(path) in MEASURED.get(feature, ())


def _bucket(n: int, ladder: Sequence[int]) -> int:
    for b in ladder:
        if n <= b:
            return b
    raise ValueError(f"{n} tokens exceed the largest bucket, {ladder[-1]}")


def _join(procs: Sequence[Any], seconds: float) -> None:
    """Waits at most `seconds` for all of these processes to end."""
    deadline = time.time() + seconds
    for p in procs:
        p.join(timeout=max(0.0, deadline - time.time()))


def pack(
    state: list[int],
    questions: list[list[int]],
    *,
    pad_id: int,
    state_buckets: Sequence[int] = STATE_BUCKETS,
    question_buckets: Sequence[int] = QUESTION_BUCKETS,
    row_buckets: Sequence[int] = ROW_BUCKETS,
) -> dict[str, Any]:
    """One pass's inputs: the state padded to its bucket, then the questions back to back,
    padded to theirs. A question's tokens sit at positions len(state) onward, as in its own
    prompt; `qid` says which question each question token belongs to (-1: padding)."""
    s = len(state)
    total = sum(len(q) for q in questions)
    sb = _bucket(s, state_buckets)
    pb = _bucket(total, question_buckets)
    nb = _bucket(len(questions), row_buckets)
    ids = np.full(sb + pb, pad_id, dtype=np.int32)
    positions = np.zeros(sb + pb, dtype=np.int32)
    ids[:s] = state
    positions[:s] = np.arange(s)
    qid = np.full(pb, -1, dtype=np.int32)
    rows = np.zeros(nb, dtype=np.int32)
    off = 0
    for i, q in enumerate(questions):
        ids[sb + off : sb + off + len(q)] = q
        positions[sb + off : sb + off + len(q)] = s + np.arange(len(q))
        qid[off : off + len(q)] = i
        rows[i] = sb + off + len(q) - 1
        off += len(q)
    state_valid = np.zeros(sb, dtype=bool)
    state_valid[:s] = True
    return {
        "ids": ids,
        "positions": positions,
        "state_valid": state_valid,
        "qid": qid,
        "rows": rows,
        "state_bucket": np.int64(sb),
        "question_bucket": np.int64(pb),
        "questions": np.int64(len(questions)),
    }


# Compiled at load, as (state tokens, question tokens, questions): five questions in each token
# bucket from 640 to 1,280, a short one-question request, and 30 questions over 1,024 tokens.
WARM = (
    *((t - 520, 520, 5) for t in (640, 768, 896, 1024, 1152, 1280)),
    (100, 28, 1),
    (1024, 1530, 30),
)
# Joint packing: the state and the questions back to back in one bucket of tokens.
TOKEN_BUCKETS = (
    tuple(range(128, 2048, 128))
    + tuple(range(2048, 4096, 256))
    + (
        4096,
        4608,
        5120,
        6144,
        7168,
        8192,
        10240,
        12288,
        14336,
        16384,
        20480,
        24576,
        28672,
        32768,
        34816,
        36864,
    )
)

# STRANDS_NEURON_BUCKETS=fine: 256-token steps up to 8,192 and 1,024-token steps up to 16,384
# (less padding for many-question prompts, at about 11 more compiled shapes for JevBench-like
# 30-question traffic).
TOKEN_BUCKETS_FINE = (
    tuple(range(128, 2048, 128))
    + tuple(range(2048, 8192, 256))
    + tuple(range(8192, 16384, 1024))
    + tuple(b for b in TOKEN_BUCKETS if b >= 16384)
)


def pack_joint(
    state: list[int],
    questions: list[list[int]],
    *,
    pad_id: int,
    token_buckets: Sequence[int] = TOKEN_BUCKETS,
    row_buckets: Sequence[int] = ROW_BUCKETS,
) -> dict[str, Any]:
    """One pass's inputs as one bucket: the state, each question after it (at positions
    len(state) onward, as in its own prompt), then padding; `qid` marks each token's part
    (STATE, a question's index, -1 for padding) and `state_valid` each token's request (STATE:
    the only one; pack_many packs several)."""
    from .neuron_model import STATE

    s = len(state)
    total = s + sum(len(q) for q in questions)
    tb = _bucket(total, token_buckets)
    nb = _bucket(len(questions), row_buckets)
    ids = np.full(tb, pad_id, dtype=np.int32)
    positions = np.zeros(tb, dtype=np.int32)
    qid = np.full(tb, -1, dtype=np.int32)
    ids[:s], positions[:s], qid[:s] = state, np.arange(s), STATE
    rows = np.zeros(nb, dtype=np.int32)
    off = s
    for i, q in enumerate(questions):
        ids[off : off + len(q)] = q
        positions[off : off + len(q)] = s + np.arange(len(q))
        qid[off : off + len(q)] = i
        rows[i] = off + len(q) - 1
        off += len(q)
    return {
        "ids": ids,
        "positions": positions,
        "state_valid": np.full(tb, STATE, dtype=np.int32),
        "qid": qid,
        "rows": rows,
        "state_bucket": np.int64(0),
        "question_bucket": np.int64(tb),
        "questions": np.int64(len(questions)),
    }


def pack_many(
    requests: Sequence[tuple[list[int], list[list[int]]]],
    *,
    pad_id: int,
    token_buckets: Sequence[int] = TOKEN_BUCKETS,
    row_buckets: Sequence[int] = ROW_BUCKETS,
    states_first: bool = False,
) -> dict[str, Any]:
    """Several requests' joint passes as one bucket: request r's state, then its questions (at
    positions len(state_r) onward, as in their own prompts), then the next request's, then
    padding; with `states_first`, every request's state, then every request's questions (the
    states are then the pass's first keys: neuron_model.Rank's state_keys). Request r's state
    tokens have qid STATE - r, the questions are numbered across the requests, and `state_valid` is each token's request, as the qid of its state (padding:
    request 0's). A token sees its own request's state and, for a question's, its own question,
    so each question's row is what it is alone; one request packs exactly as pack_joint."""
    from .neuron_model import STATE

    for state, questions in requests:
        # An empty state would leave its questions' rows bounded to nothing of their own (and
        # batch_tables would hand them request 0's state): every request needs one state token.
        if not state or not questions:
            raise ValueError(
                "pack_many needs at least one state token and one question per request"
            )
    if len(requests) == 1:
        ((state, questions),) = requests
        return pack_joint(
            state, questions, pad_id=pad_id, token_buckets=token_buckets, row_buckets=row_buckets
        )
    total = sum(len(s) + sum(len(q) for q in qs) for s, qs in requests)
    nq = sum(len(qs) for _, qs in requests)
    tb = _bucket(total, token_buckets)
    nb = _bucket(nq, row_buckets)
    ids = np.full(tb, pad_id, dtype=np.int32)
    positions = np.zeros(tb, dtype=np.int32)
    qid = np.full(tb, -1, dtype=np.int32)
    seg = np.full(tb, STATE, dtype=np.int32)
    rows = np.zeros(nb, dtype=np.int32)
    off = g = 0
    if states_first:
        for r, (state, _) in enumerate(requests):
            s = len(state)
            ids[off : off + s], positions[off : off + s] = state, np.arange(s)
            qid[off : off + s] = seg[off : off + s] = STATE - r
            off += s
    for r, (state, questions) in enumerate(requests):
        s, code = len(state), STATE - r
        if not states_first:
            ids[off : off + s], positions[off : off + s] = state, np.arange(s)
            qid[off : off + s] = seg[off : off + s] = code
            off += s
        for q in questions:
            ids[off : off + len(q)] = q
            positions[off : off + len(q)] = s + np.arange(len(q))
            qid[off : off + len(q)], seg[off : off + len(q)] = g, code
            rows[g] = off + len(q) - 1
            off += len(q)
            g += 1
    return {
        "ids": ids,
        "positions": positions,
        "state_valid": seg,
        "qid": qid,
        "rows": rows,
        "state_bucket": np.int64(0),
        "question_bucket": np.int64(tb),
        "questions": np.int64(nq),
    }


def pass_groups(
    sizes: Sequence[tuple[int, int]], max_requests: int, max_tokens: int, max_rows: int
) -> list[list[int]]:
    """Consecutive runs of requests, given each one's (tokens, questions), that share a pass: at
    most `max_requests` of them, `max_tokens` tokens and `max_rows` questions together. A request
    over the limits on its own gets a pass of its own."""
    out: list[list[int]] = []
    cur: list[int] = []
    tokens = rows = 0
    for i, (t, n) in enumerate(sizes):
        if cur and (len(cur) >= max_requests or tokens + t > max_tokens or rows + n > max_rows):
            out.append(cur)
            cur, tokens, rows = [], 0, 0
        cur.append(i)
        tokens += t
        rows += n
    if cur:
        out.append(cur)
    return out


def passes(questions: list[list[int]], max_tokens: int, max_rows: int) -> list[list[int]]:
    """Consecutive runs of question indices whose tokens fit one pass's question bucket."""
    out: list[list[int]] = []
    cur: list[int] = []
    used = 0
    for i, q in enumerate(questions):
        if len(q) > max_tokens:
            raise ValueError(
                f"a question of {len(q)} tokens exceeds the largest bucket, {max_tokens}"
            )
        if cur and (used + len(q) > max_tokens or len(cur) >= max_rows):
            out.append(cur)
            cur, used = [], 0
        cur.append(i)
        used += len(q)
    if cur:
        out.append(cur)
    return out


class _HostBlas:
    """The host's readout, [rows, hidden] x [hidden, 255], on at most n BLAS threads (0: numpy's
    own pool). One thread does it in well under a millisecond, while the default pool (one
    thread per vCPU, up to 64) spins on every request, and several copies on one instance then
    take each other's vCPUs. The cap holds only while the readout runs (threadpoolctl's limit
    as a context manager), so the rest of the process -- an application that builds the backend
    in-process, tools/parity.py -- keeps its own pool. Readouts take turns under a lock: the
    limit is process-wide while it is held, and two overlapping enter/exit pairs would restore
    each other's saved limits. Needs threadpoolctl (the `neuron` extra); without it the pool is
    left as is, and that is logged once."""

    warned = False  # the missing-threadpoolctl line, once per process

    def __init__(self, n: int):
        self._limit: Any = None
        self._lock = threading.Lock()
        if n <= 0:
            return
        try:
            from threadpoolctl import ThreadpoolController
        except ImportError:
            if _HostBlas.warned:
                return
            _HostBlas.warned = True
            logger.warning(
                "STRANDS_NEURON_HOST_BLAS_THREADS=%d has no effect: threadpoolctl is not installed "
                "(pip install 'strands-decider[neuron]'); numpy's BLAS keeps one thread per vCPU, "
                "which slows several copies on one instance",
                n,
            )
            return
        ctl = ThreadpoolController()
        self._limit = lambda: ctl.limit(limits=n, user_api="blas")

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self._limit is None:
            return np.asarray(a @ b)
        with self._lock, self._limit():
            return np.asarray(a @ b)


class _Held:
    """A lock already acquired, released on leaving the with block."""

    def __init__(self, lock: threading.Lock):
        self._lock = lock

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        self._lock.release()


class _Waiting:
    """A request queued for a packed pass, its deadline (time.monotonic(); None: no bound), and
    its result: rows and the pass's timings, or an error."""

    def __init__(self, state: list[int], questions: list[list[int]], deadline: float | None = None):
        self.state, self.questions, self.deadline = state, questions, deadline
        self.tokens = len(state) + sum(len(q) for q in questions)
        self.arrived = time.monotonic()
        self.done = threading.Event()
        self.rows: np.ndarray | None = None
        self.timings: dict[str, float] = {}
        self.error: BaseException | None = None

    def fail(self, error: BaseException) -> None:
        self.error = error
        self.done.set()


class _Placed:
    """An image's placeholders in the state, for forward_patches: start and soft-token count."""

    def __init__(self, start: int, tokens: int):
        self.start, self.tokens = start, tokens

    @property
    def end(self) -> int:
        return self.start + self.tokens


class _PatchTower:
    """What forward_patches checks a caller's patches against, read once at load: the patch side
    `p`, the pooling kernel `k` (k x k patches per soft token), the most soft tokens per image,
    and whether the tower takes patches at all (the 12B's encoder-free embedder doesn't)."""

    def __init__(self, p: int, k: int, max_soft: int, takes_patches: bool):
        self.p, self.k, self.max_soft, self.takes_patches = p, k, max_soft, takes_patches

    @property
    def max_patches(self) -> int:
        return self.max_soft * self.k * self.k

    @classmethod
    def of(cls, path: str) -> _PatchTower:
        import transformers

        from .neuron_vision import is_unified

        vc = transformers.AutoConfig.from_pretrained(path).vision_config
        soft = getattr(vc, "default_output_length", None) or getattr(vc, "num_soft_tokens", None)
        return cls(
            p=int(vc.patch_size),
            k=int(vc.pooling_kernel_size),
            max_soft=int(soft or 280),
            takes_patches=not is_unified(vc),
        )


class NeuronBackend:
    """A `strands_decider.decision.DecisionBackend` on Trainium2: Gemma 4's text decoder split
    over `tp` NeuronCores. `forward` may be called from several threads; calls take turns."""

    _closed = False
    _broken = ""  # why the backend shut itself down

    def __init__(
        self,
        path: str,
        *,
        tp: int = _DEFAULT_TP,
        compile: bool = True,
        max_length: int = 32768,
        timeout: float = 7200.0,
        opts: dict[str, Any] | None = None,
    ):
        import multiprocessing as mp

        import transformers

        text = transformers.AutoConfig.from_pretrained(path).get_text_config()
        self.pad_id = int(text.pad_token_id or 0)
        self.tp = tp
        self.compiled = compile
        self.timeout = timeout
        self._in_step = True  # every rank has left request _req, or rank 0 has answered it
        self._failure = ""  # the first error in request _req, until the ranks are in step
        self._sent = 0.0
        self.state_buckets = (
            *(b for b in STATE_BUCKETS if b < max_length),
            _bucket(max_length, STATE_BUCKETS),
        )
        self.question_buckets = QUESTION_BUCKETS
        self.row_buckets = ROW_BUCKETS
        self.opts = {
            "compile": compile,
            "max_positions": self.state_buckets[-1] + self.question_buckets[-1],
            # NKI joint attention: on by default for the checkpoints it was measured on.
            "nki_joint": measured_default(path, "nki_joint"),
            # Each rank's glibc mmap threshold (neuron_model._host_malloc); 0: glibc's default.
            "mmap_threshold": MMAP_THRESHOLD,
            **(opts or {}),
        }
        self.opts["mmap_threshold"] = mmap_threshold(self.opts["mmap_threshold"])
        # The state-key ladder (NKI_STATE_KEYS): with one, packed passes lay out the states first.
        self.state_keys = tuple(self.opts.get("nki_state_keys", ()))
        self.joint_max = int((opts or {}).get("joint_max", 4096))
        self.token_buckets = (
            TOKEN_BUCKETS_FINE if (opts or {}).get("fine_buckets") else TOKEN_BUCKETS
        )
        # Cross-request packing (STRANDS_NEURON_MAX_REQUESTS_PER_PASS etc.): concurrent requests
        # whose joint passes fit together share one device pass (pack_many).
        self.max_requests_per_pass = max(1, int((opts or {}).get("max_requests_per_pass", 1)))
        self.pack_max_tokens = int((opts or {}).get("pack_max_tokens", 4096))
        if (
            self.max_requests_per_pass > 1
            and not 0 < self.pack_max_tokens <= self.token_buckets[-1]
        ):
            raise ValueError(
                f"STRANDS_NEURON_PACK_MAX_TOKENS={self.pack_max_tokens} must be between 1 and the "
                f"largest joint bucket, {self.token_buckets[-1]} tokens"
            )
        self.pack_wait_s = float((opts or {}).get("pack_wait_ms", 0.0)) / 1e3
        self._queue: list[_Waiting] = []
        self._queued = threading.Condition()
        self._packer: threading.Thread | None = None
        self._inflight: list[_Waiting] = []  # the packer's current pass, released by close()
        self.pack_stats = {"passes": 0, "requests": 0, "max_requests": 0}
        self._lock = threading.Lock()
        self._req = 0
        self._timings = threading.local()
        self.warm_s: dict[str, float] = {}
        # The readout is applied here (the core's weight=None path), the weight rounded to bf16
        # and widened once at load rather than on every request.
        from ..core import DecisionConfig, load_readout
        from ..core.readout import round_to_bf16

        cfg = DecisionConfig.load(path)
        self._softcap, self._temperature = cfg.final_logit_softcapping, cfg.temperature
        self._w64 = round_to_bf16(load_readout(path)).astype(np.float64).T.copy()
        self._blas = _HostBlas(int((opts or {}).get("host_blas_threads", 1)))
        self.applies_readout = bool((opts or {}).get("applies_readout", True))
        # Images (STRANDS_NEURON_VISION; on by default for the checkpoints in MEASURED): Gemma 4's
        # image processor on the host, the vision tower on every rank. Both sides follow one
        # decision made here (neuron_vision.vision_problem: the checkpoint takes images and has
        # the tower's weights; any rank count splits, over groups when it doesn't divide);
        # otherwise image requests get 422 (NO_VISION) and a warning says why, rather than a
        # load or request failure.
        self.image_processor: Any = None
        want = (opts or {}).get("vision")
        if want is None:
            on = measured_default(path, "vision")
            self.vision_problem: str | None = (
                None if on else "off: not measured for this checkpoint (STRANDS_NEURON_VISION=1)"
            )
        else:
            on = bool(want)
            self.vision_problem = None if on else "off (STRANDS_NEURON_VISION=0)"
        if on:
            from .neuron_vision import vision_problem

            self.vision_problem = vision_problem(path)
            if self.vision_problem is None:
                from .images import load_image_processor

                self.image_processor = load_image_processor(path, lambda: _image_processor(path))
                if self.image_processor is None:
                    self.vision_problem = "its image processor didn't load"
            if self.vision_problem is not None:
                warnings.warn(
                    f"--device neuron: images are refused for this checkpoint: {self.vision_problem}",
                    stacklevel=2,
                )
        self.opts["vision"] = self.image_processor is not None
        # forward_patches' tower geometry, from the checkpoint's vision config, and whether its
        # tower takes patches (Gemma 4's; not the 12B's encoder-free embedder).
        self.patch_tower: _PatchTower | None = None
        if self.image_processor is not None:
            self.patch_tower = _PatchTower.of(path)
        ctx = mp.get_context("spawn")
        # One pipe per rank: a message is pickled once and written to every rank's pipe.
        ends = [ctx.Pipe(duplex=True) for _ in range(tp)]
        self._conns = [a for a, _ in ends]
        # The ranks meet through a file in a directory only this user can open (mkdtemp: 0700),
        # removed by close(); no rendezvous socket.
        self._store_dir = tempfile.mkdtemp(prefix="strands-neuron-")
        store = os.path.join(self._store_dir, "store")
        from .neuron_model import worker_main

        self._procs = [
            ctx.Process(
                target=worker_main,
                args=(r, tp, store, path, self.opts, ends[r][1]),
                daemon=True,
            )
            for r in range(tp)
        ]
        for p in self._procs:
            p.start()
        import atexit

        atexit.register(self.close)
        ready = 0
        while ready < tp:
            msg = self._get(timeout)
            if msg[0] == "error":
                self.close()
                raise RuntimeError(f"Neuron rank {msg[2]} failed to start:\n{msg[3]}")
            if msg[0] == "ready":
                ready += 1

    def _get(self, timeout: float) -> Any:
        from multiprocessing.connection import wait

        deadline = time.time() + timeout
        while True:
            ready: list[Any] = wait(self._conns, timeout=min(5.0, max(0.0, deadline - time.time())))
            if ready:
                try:
                    return ready[0].recv()
                except (EOFError, OSError):  # that rank's process is gone
                    time.sleep(1)
            dead = [r for r, p in enumerate(self._procs) if not p.is_alive()]
            if dead:
                raise self._shut_down(f"Neuron rank(s) {dead} exited") from None
            if time.time() > deadline:
                raise TimeoutError("no answer from the Neuron ranks") from None

    def _send(self, msg: tuple[Any, ...]) -> None:
        from multiprocessing.reduction import ForkingPickler

        buf = bytes(ForkingPickler.dumps(msg))
        for c in self._conns:
            with contextlib.suppress(OSError):  # that rank's process is gone: _get reports it
                c.send_bytes(buf)

    def _request(self, kind: str, *args: Any, answer: str = "result", n: int = 1) -> list[Any]:
        """Sends the ranks one request (the lock held) and returns their `n` answers; a rank's
        error in it is raised. A rank that fails alone leaves the others blocked in a collective,
        and its next request would pair with them there and give wrong rows. So unless the last
        request was answered, nothing is sent before every rank has left it (`_sync`)."""
        if self._closed:
            raise self._closed_error()
        if not self._in_step:
            self._sync()
        self._in_step = False
        self._req += 1
        self._sent = time.time()
        self._send((kind, self._req, *args))
        out: list[Any] = []
        while len(out) < n:
            msg = self._get(self._sent + self.timeout - time.time())
            if msg[0] == "error":
                self._note(*msg[1:])
                if msg[1] == self._req:
                    with contextlib.suppress(RuntimeError):  # shut down: later calls say so
                        self._sync()
                    raise RuntimeError(f"Neuron rank {msg[2]} failed:\n{msg[3]}")
            elif msg[0] == answer and msg[1] == self._req:
                out.append(msg)
        self._in_step = True
        return out

    def _note(self, req: int, rank: int, trace: str) -> None:
        """Logs a rank's error. An error of an earlier request is only logged: rank 0 had answered
        that request, so the rank failed after its last collective."""
        # The exception's own first line: the one after the last frame, whose lines are indented.
        rest = trace.strip().rpartition('\n  File "')[2].splitlines()
        error = next((line for line in rest[1:] if not line.startswith(" ")), rest[-1])
        what = f"Neuron rank {rank} failed in request {req} ({error})"
        logger.warning(what)
        if req == self._req:
            self._failure = self._failure or what

    def _sync(self) -> None:
        """Waits until every rank has left request `_req`. If a rank failed in it and another
        doesn't leave it in time (SYNC_S), that one is blocked, and the backend shuts down. Ranks
        that are only slow raise TimeoutError and may still recover."""
        self._send(("sync", self._req))
        left = set(range(self.tp))
        while left:
            wait = self.timeout
            if self._failure:
                wait = min(wait, max(SYNC_S, time.time() - self._sent))
            try:
                msg = self._get(wait)
            except TimeoutError:
                if not self._failure:
                    raise
                raise self._shut_down(f"rank(s) {sorted(left)} never left it") from None
            if msg[0] == "error":
                self._note(*msg[1:])
            elif msg[0] == "synced" and msg[1] == self._req:
                left.discard(msg[2])
        self._in_step, self._failure = True, ""

    def _shut_down(self, why: str) -> RuntimeError:
        """Stops the ranks, which can't serve another request, and returns the error to raise."""
        if not self._closed:
            self._broken = f"{self._failure}, {why}" if self._failure else why
            logger.error("%s", self._closed_error())
            self.close()
        return self._closed_error()

    def _closed_error(self) -> RuntimeError:
        """What every call raises once the backend is closed."""
        closed = "the Neuron backend is closed"
        return RuntimeError(
            f"{self._broken}: {closed}, restart the server" if self._broken else closed
        )

    @property
    def takes_images(self) -> bool:
        return self.image_processor is not None

    @property
    def image_problem(self) -> str | None:
        return None if self.takes_images else NO_VISION

    def describe(self) -> dict[str, Any]:
        return {
            **({"status": "closed"} if self._closed else {}),
            "backend": "neuron",
            "device": f"neuron (tensor parallel over {self.tp} NeuronCores)",
            "dtype": self.opts.get("dtype", "bfloat16"),
            "reuse_state": True,
            "compiled": self.compiled,
            "state_buckets": list(self.state_buckets),
            "question_buckets": list(self.question_buckets),
            "vision": self.vision_problem or "on",
            "packing": {
                "max_requests_per_pass": self.max_requests_per_pass,
                "max_tokens": self.pack_max_tokens,
                "wait_ms": self.pack_wait_s * 1e3,
                **self.pack_stats,
            },
        }

    @property
    def default_concurrency(self) -> int:
        """Requests a decision engine lets in at once by default: 1, or with cross-request
        packing twice max_requests_per_pass (a pass's worth queued while one runs)."""
        k = self.max_requests_per_pass
        return 1 if k <= 1 else 2 * k

    @property
    def takes_deadline(self) -> bool:
        """The engine passes each request's deadline (its --queue-timeout from arrival) to
        forward."""
        return True

    def _packable(self, state: list[int], questions: list[list[int]]) -> bool:
        """A text request that is one joint pass of at most pack_max_tokens tokens."""
        tokens = len(state) + sum(len(q) for q in questions)
        return (
            0 < len(state) <= self.joint_max
            and tokens <= min(self.pack_max_tokens, self.token_buckets[-1])
            and 0 < len(questions) <= self.row_buckets[-1]
        )

    @property
    def last_timings(self) -> dict[str, float]:
        """The device timings of the calling thread's last forward or forward_many: the passes
        that served it (a packed pass's are shared by the requests in it). Per thread, so that
        concurrent callers and the packer thread don't overwrite each other's."""
        t: dict[str, float] = getattr(self._timings, "t", {})
        return t

    def _set_timings(self, t: dict[str, float]) -> None:
        self._timings.t = t

    def forward_many(
        self,
        requests: Sequence[tuple[list[int], list[list[int]]]],
        deadline: float | None = None,
    ) -> list[np.ndarray]:
        """`forward` of each (state, questions) text request, packing consecutive requests that
        fit together (at most max_requests_per_pass, pack_max_tokens tokens) into one pass each.
        Each request's rows are what `forward` gives it alone, up to rounding. The passes run in
        this thread, under one hold of the device for the whole call: waited for until `deadline`
        (time.monotonic(); None: no bound), then EngineBusy before any pass runs, so a call never
        runs some passes and then discards them. The readout runs after the device is released,
        as in `forward`. RuntimeError once closed, also if close() comes between two passes."""
        hidden: list[np.ndarray | None] = [None] * len(requests)
        can = [self.max_requests_per_pass > 1 and self._packable(s, q) for s, q in requests]
        timings: dict[str, float] = {}
        i = 0
        with self._device(deadline):
            while i < len(requests):
                if not can[i]:
                    hidden[i], t = self._passes_alone(*requests[i])
                    for k, v in t.items():
                        timings[k] = timings.get(k, 0.0) + v
                    i += 1
                    continue
                j = i
                while j < len(requests) and can[j]:
                    j += 1
                run = list(range(i, j))
                sizes = [(len(s) + sum(map(len, q)), len(q)) for s, q in (requests[k] for k in run)]
                for grp in pass_groups(
                    sizes, self.max_requests_per_pass, self.pack_max_tokens, self.row_buckets[-1]
                ):
                    if self._closed:
                        raise self._closed_error()
                    hidden_rows, t = self._run_packed([requests[run[g]] for g in grp])
                    for k, v in t.items():
                        timings[k] = timings.get(k, 0.0) + v
                    for g, h in zip(grp, hidden_rows, strict=True):
                        hidden[run[g]] = h
                i = j
        self._set_timings(timings)
        rows = [h for h in hidden if h is not None]
        return [self.readout(h) for h in rows] if self.applies_readout else rows

    def _device(self, deadline: float | None) -> Any:
        """The device lock, waited for until `deadline` (time.monotonic(); None: no bound). Raises
        EngineBusy past it, and RuntimeError once the backend is closed."""
        if getattr(self, "_closed", False):
            raise self._closed_error()
        left = None if deadline is None else deadline - time.monotonic()
        if not self._lock.acquire(timeout=-1 if left is None else max(0.0, left)):
            raise EngineBusy("the engine is busy: the device did not come free in --queue-timeout")
        if getattr(self, "_closed", False):
            self._lock.release()
            raise self._closed_error()
        return _Held(self._lock)

    def _run_packed(
        self, reqs: Sequence[tuple[list[int], list[list[int]]]]
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        """One pass of several requests (the lock held): each request's hidden rows, float32,
        and the pass's timings."""
        batch = pack_many(
            reqs,
            pad_id=self.pad_id,
            token_buckets=self.token_buckets,
            row_buckets=self.row_buckets,
            states_first=bool(self.state_keys),
        )
        out, t = self._run(batch)
        self.pack_stats["passes"] += 1
        self.pack_stats["requests"] += len(reqs)
        self.pack_stats["max_requests"] = max(self.pack_stats["max_requests"], len(reqs))
        rows, off = [], 0
        for _, qs in reqs:
            rows.append(np.asarray(out[off : off + len(qs)], dtype=np.float32))
            off += len(qs)
        return rows, dict(t)

    def _forward_queued(
        self, state: list[int], questions: list[list[int]], deadline: float | None = None
    ) -> np.ndarray:
        """Queues the request for the packer thread and waits for its rows. The packer takes
        requests from the queue only once it holds the device, so a request waits in the queue
        while the device is busy, and one still queued at `deadline` leaves it with EngineBusy. A
        request the packer has taken is in the pass that is running."""
        w = _Waiting(state, questions, deadline)
        with self._queued:
            if getattr(self, "_closed", False):
                raise self._closed_error()
            if self._packer is None:
                self._packer = threading.Thread(
                    target=self._pack_loop, name="strands-neuron-packer", daemon=True
                )
                self._packer.start()
            self._queue.append(w)
            self._queued.notify_all()
        left = None if deadline is None else max(0.0, deadline - time.monotonic())
        if not w.done.wait(left):
            with self._queued:
                if w in self._queue:
                    self._queue.remove(w)
                    raise EngineBusy(
                        "the engine is busy: no packed pass took the request in --queue-timeout"
                    )
            w.done.wait()  # taken into the pass running now
        if w.error is not None:
            raise w.error
        assert w.rows is not None
        self._set_timings(w.timings)
        return w.rows

    def _wait_queued(self) -> bool:
        """Waits for a queued request (and, with pack_wait_ms, for max_requests_per_pass of
        them or that long after the head arrived). False once closed."""
        with self._queued:
            while not self._queue and not getattr(self, "_closed", False):
                self._queued.wait(1.0)
            if not self._queue:
                return False
            until = self._queue[0].arrived + self.pack_wait_s
            while len(self._queue) < self.max_requests_per_pass and not getattr(
                self, "_closed", False
            ):
                left = until - time.monotonic()
                if left <= 0:
                    break
                self._queued.wait(left)
            return bool(self._queue)

    def _take(self) -> list[_Waiting]:
        """With the device held: the next pass's requests, the queue's head and those after it
        that fit with it. A queued request whose deadline has passed fails with EngineBusy
        instead (its caller may not have looked yet)."""
        with self._queued:
            now = time.monotonic()
            keep = []
            for w in self._queue:
                if w.deadline is not None and w.deadline <= now:
                    w.fail(
                        EngineBusy(
                            "the engine is busy: no packed pass took the request in --queue-timeout"
                        )
                    )
                else:
                    keep.append(w)
            if not keep:
                self._queue = []
                return []
            sizes = [(w.tokens, len(w.questions)) for w in keep]
            n = len(
                pass_groups(
                    sizes, self.max_requests_per_pass, self.pack_max_tokens, self.row_buckets[-1]
                )[0]
            )
            take, self._queue = keep[:n], keep[n:]
            self._inflight = take
            return take

    def _pack_loop(self) -> None:
        """The packer thread: takes the device, then the queued requests that fit one pass, and
        runs them together. Requests are not taken while another pass (packed or not) holds the
        device, so each waits in the queue under its own deadline until the device is free."""
        while not getattr(self, "_closed", False):
            if not self._wait_queued():
                continue
            try:
                held = self._device(None)
            except RuntimeError:  # closed: close() has failed what is still queued
                return
            with held:
                take = self._take()
                if not take:
                    continue
                try:
                    rows, t = self._run_packed([(w.state, w.questions) for w in take])
                except BaseException as e:  # delivered to each waiting caller
                    for w in take:
                        w.fail(e)
                    continue
                finally:
                    self._inflight = []
                for w, r in zip(take, rows, strict=True):
                    w.rows, w.timings = r, t
                    w.done.set()

    def forward(
        self,
        state: list[int],
        questions: list[list[int]],
        images: Sequence[RenderedImage] = (),
        deadline: float | None = None,
    ) -> np.ndarray:
        """Each question after the shared state under prefix_bidir, seeing no other question:
        the final-norm hidden state at each question's last token, float32, [questions, hidden].
        `deadline` (time.monotonic()): the latest a request may still be waiting for the device
        or a packed pass; past it, EngineBusy (the engine's 503)."""
        if images and not self.takes_images:
            raise ValueError(NO_VISION)
        if not images and self.max_requests_per_pass > 1 and self._packable(state, questions):
            # Shares a pass with the requests queued with it (the packer thread).
            hidden = self._forward_queued(state, questions, deadline)
            return self.readout(hidden) if self.applies_readout else hidden
        return self._forward_alone(state, questions, images, deadline=deadline)

    def _forward_alone(
        self,
        state: list[int],
        questions: list[list[int]],
        images: Sequence[RenderedImage | _Placed] = (),
        deadline: float | None = None,
        pixels: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """`forward` in this thread's own passes (not packed with other requests). `pixels`:
        the images' tower inputs when the caller made them (forward_patches)."""
        t_img = time.time()
        if images and pixels is None:
            pixels = self._image_inputs([im for im in images if isinstance(im, RenderedImage)])
        t_img = time.time() - t_img
        with self._device(deadline):
            hidden, timings = self._passes_alone(state, questions, images, pixels)
        if images:
            timings["image_inputs_s"] = t_img
        self._set_timings(timings)
        return self.readout(hidden) if self.applies_readout else hidden

    def _passes_alone(
        self,
        state: list[int],
        questions: list[list[int]],
        images: Sequence[RenderedImage | _Placed] = (),
        pixels: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """The request's own passes (the device held): its hidden rows, float32, and timings."""
        rows: list[np.ndarray] = []
        timings: dict[str, float] = {}
        room = self.question_buckets[-1]
        if len(state) <= self.joint_max:
            room = min(room, self.token_buckets[-1] - len(state))
        key = None  # the request's images: encoded on its first pass, reused by the others
        runs = passes(questions, room, self.row_buckets[-1])
        for n, run in enumerate(runs):
            if self._closed:  # close() between two of the request's passes
                raise self._closed_error()
            batch = self._pack(state, [questions[i] for i in run])
            if pixels is not None:
                batch["images"] = self._image_batch(pixels, images, len(batch["ids"]))
                if key is None:
                    key = self._req + 1  # this pass's id (_run), unique per request
                else:
                    # The ranks keep the first pass's soft tokens: no pixels resent.
                    batch["images"].update(pixels=None, positions=None)
                # After the request's last pass the ranks drop its soft tokens.
                batch["images"].update(key=key, last=n == len(runs) - 1)
            out, t = self._run(batch)
            rows.extend(out[: len(run)])
            for k, v in t.items():
                timings[k] = timings.get(k, 0.0) + v
        return np.stack(rows).astype(np.float32), timings

    def forward_patches(
        self,
        state: list[int],
        questions: list[list[int]],
        images: Sequence[tuple[int, int, int, np.ndarray]],
        deadline: float | None = None,
    ) -> np.ndarray:
        """`forward` for a caller that has already decoded, resized and patchified its images (as
        Infinity's Gemma 4 processor does): each image as (start, patch rows, patch columns,
        patches [rows * cols, p * p * 3] float32 in [0, 1], HWC per patch, row-major; p is the
        vision config's patch_size, 16), its placeholders at state[start : start + rows * cols /
        k^2] (k: pooling_kernel_size, 3). Gemma 4's tower only (not the 12B's embedder).

        Everything is checked on the host, before the call waits for the device, and a mismatch
        raises ValueError: rows and cols above 0 and multiples of k, at most the tower's patches
        (default_output_length x k^2), the patches' shape, finite values in [0, 1], and each
        image's placeholders inside the state, not overlapping another image's, and all of them
        image placeholder tokens; and the state's image placeholder tokens all covered by the
        images (their soft tokens in total equal the state's placeholders, also with no images)."""
        from ..core import CONTROL_TOKEN_IDS
        from ..core.images import IMAGE_SOFT

        placeholder = CONTROL_TOKEN_IDS[IMAGE_SOFT]
        ids = np.asarray(state)
        in_state = int((ids == placeholder).sum())
        if not images:
            if in_state:
                raise ValueError(
                    f"the state has {in_state} image placeholder tokens ({IMAGE_SOFT}) and no "
                    "images cover them"
                )
            return self.forward(state, questions, deadline=deadline)
        tower = getattr(self, "patch_tower", None)
        if not self.takes_images or tower is None:
            raise ValueError(NO_VISION)
        if not tower.takes_patches:
            raise ValueError(
                "forward_patches takes Gemma 4's vision tower's patches only; this checkpoint's "
                "images go through its encoder-free embedder (use forward)"
            )
        k, width = tower.k, tower.p * tower.p * 3
        px: list[np.ndarray] = []
        pos: list[np.ndarray] = []
        placed: list[_Placed] = []
        for i, image in enumerate(images):
            try:
                start, rows, cols, patches = image
                start, rows, cols = (operator.index(v) for v in (start, rows, cols))
            except (TypeError, ValueError):
                raise ValueError(
                    f"image {i}: expected (start, rows, cols, patches) with integer start, rows "
                    "and cols"
                ) from None
            what = f"image {i} ({rows} x {cols} patches at token {start})"
            n = rows * cols
            if rows <= 0 or cols <= 0 or rows % k or cols % k:
                raise ValueError(f"{what}: rows and cols must be positive multiples of {k}")
            if n > tower.max_patches:
                raise ValueError(f"{what}: more than the tower's {tower.max_patches} patches")
            patches = np.asarray(patches)
            if patches.shape != (n, width):
                raise ValueError(
                    f"{what}: patches must be [{n}, {width}] (rows * cols, {tower.p} x "
                    f"{tower.p} x 3), got {list(patches.shape)}"
                )
            if not np.issubdtype(patches.dtype, np.floating):
                raise ValueError(f"{what}: patches must be floats in [0, 1], got {patches.dtype}")
            if not np.isfinite(patches).all():
                raise ValueError(f"{what}: patches must be finite")
            if patches.min() < 0 or patches.max() > 1:
                raise ValueError(
                    f"{what}: patches must be in [0, 1] (rescaled by 1/255), got "
                    f"{float(patches.min())} to {float(patches.max())}"
                )
            im = _Placed(start, n // (k * k))
            if im.start < 0 or im.end > len(ids):
                raise ValueError(f"{what}: its {im.tokens} placeholders run outside the state")
            if not (ids[im.start : im.end] == placeholder).all():
                raise ValueError(
                    f"{what}: state[{im.start}:{im.end}] must be {im.tokens} image placeholder "
                    f"tokens ({IMAGE_SOFT}, id {placeholder})"
                )
            for j, other in enumerate(placed):
                if im.start < other.end and other.start < im.end:
                    raise ValueError(f"{what}: its placeholders overlap image {j}'s")
            # The processor's convert_image_to_patches lays each patch out (p, p, C): HWC.
            gx, gy = np.meshgrid(np.arange(cols), np.arange(rows), indexing="xy")
            p_ = np.full((tower.max_patches, 2), -1, dtype=np.int64)
            p_[:n] = np.stack([gx, gy], axis=-1).reshape(n, 2)
            x = np.zeros((tower.max_patches, width), dtype=np.float32)
            x[:n] = patches
            px.append(x)
            pos.append(p_)
            placed.append(im)
        covered = sum(im.tokens for im in placed)
        if covered != in_state:
            raise ValueError(
                f"the images cover {covered} of the state's {in_state} image placeholder tokens "
                f"({IMAGE_SOFT}): each run of placeholders needs its image, of its size"
            )
        return self._forward_alone(
            state, questions, placed, deadline=deadline, pixels={"pixels": px, "positions": pos}
        )

    def _image_inputs(self, images: Sequence[RenderedImage]) -> dict[str, Any]:
        """The vision tower's inputs: each image's pixels (`image_pixels`) through Gemma 4's image
        processor with its own resize off, as the transformers backend gives them. Each image is
        patchified and padded to the processor's fixed patch count on its own."""
        from .images import image_pixels

        px, pos = [], []
        for im in images:
            out = self.image_processor(
                images=[image_pixels(im)], do_resize=False, return_tensors="np"
            )
            px.append(np.ascontiguousarray(out["pixel_values"][0], dtype=np.float32))
            pos.append(np.ascontiguousarray(out["image_position_ids"][0], dtype=np.int64))
        return {"pixels": px, "positions": pos}

    @staticmethod
    def _image_batch(
        pixels: dict[str, Any], images: Sequence[RenderedImage | _Placed], tokens: int
    ) -> dict[str, Any]:
        """A pass's image fields: the pixels and positions, each image's soft-token count, and
        `where` [tokens] int32, each packed token's soft-token row (-1: text). The state comes
        first in both packings, so an image's placeholders are packed tokens start..end."""
        where = np.full(tokens, -1, dtype=np.int32)
        row = 0
        for im in images:
            where[im.start : im.end] = np.arange(row, row + im.tokens, dtype=np.int32)
            row += im.tokens
        return {
            **pixels,
            "soft": [im.tokens for im in images],
            "where": where,
            "where_n": row,
        }

    def readout(self, hidden: np.ndarray) -> np.ndarray:
        """Each row's probabilities over all 255 codes: the core's readout_logits arithmetic
        (z = bf16(W bf16(h)), products summed in float64) and code_probabilities' soft-cap and
        temperature in float32. The core keeps a question's own k codes and renormalizes them,
        which equals the softmax over those k."""
        from ..core.readout import round_to_bf16

        h64 = round_to_bf16(hidden).astype(np.float64)
        z = round_to_bf16(self._blas.matmul(h64, self._w64).astype(np.float32))
        c, t = np.float32(self._softcap), np.float32(self._temperature)
        sc = np.tanh(z / c) * c / t
        e = np.exp(sc - sc.max(axis=-1, keepdims=True))
        out: np.ndarray = (e / e.sum(axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)
        return out

    def _pack(self, state: list[int], questions: list[list[int]]) -> dict[str, Any]:
        # Joint packing up to `joint_max` state tokens; past it, the split pass, whose state
        # attention runs in the NKI flash kernel and whose padding is a small share.
        if len(state) <= self.joint_max:
            return pack_joint(
                state,
                questions,
                pad_id=self.pad_id,
                token_buckets=self.token_buckets,
                row_buckets=self.row_buckets,
            )
        return pack(
            state,
            questions,
            pad_id=self.pad_id,
            state_buckets=self.state_buckets,
            question_buckets=self.question_buckets,
            row_buckets=self.row_buckets,
        )

    def _run(self, batch: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
        _, _, out, timings = self._request("forward", batch)[0]
        return out, timings

    def warm(self, shapes: Sequence[tuple[int, int, int]]) -> dict[str, float]:
        """Compiles (or loads from the cache) the graphs of each (state, questions' tokens,
        questions) shape, so requests in those buckets don't pay for it."""
        out = {}
        for s, qt, nq in shapes:
            per = max(1, qt // max(1, nq))
            qs = [[self.pad_id] * per for _ in range(nq)]
            t = time.time()
            self.forward([self.pad_id] * s, qs)
            out[f"{s}/{qt}/{nq}"] = time.time() - t
        return out

    def warm_packed(self) -> dict[str, float]:
        """With cross-request packing: one pass in every joint token bucket up to
        pack_max_tokens, so that a packed pass never loads or compiles a graph mid-request (a
        packed pass lands in buckets its requests alone don't reach)."""
        out = {}
        for tb in self.token_buckets:
            if tb > min(self.pack_max_tokens, self.joint_max + self.question_buckets[-1]):
                break
            t = time.time()
            # Every row bucket too (the final norm's graph): 1 question, then each bucket's most.
            for nq in (1, *(r for r in self.row_buckets if r < tb // 2)):
                with self._device(None):
                    self._run_packed([([self.pad_id] * (tb - nq), [[self.pad_id]] * nq)])
            # ...and each step of the state-key ladder below the bucket's keys (a pass whose
            # states fit it: its own graphs; neuron_model.Rank._state_cap)
            for c in self.state_keys:
                if c < -(-tb // 512) * 512 and c < tb:
                    with self._device(None):
                        self._run_packed([([self.pad_id] * c, [[self.pad_id] * (tb - c)])])
            out[f"packed/{tb}"] = time.time() - t
        return out

    def profile(
        self,
        state: list[int],
        questions: list[list[int]],
        outdir: str,
        modes: Sequence[str] = ("runtime", "device"),
        reps: int = 3,
    ) -> dict[str, Any]:
        """One pass of `questions` over `state`, profiled on rank 0 into `outdir`."""
        batch = self._pack(state, questions)
        with self._lock:
            msg = self._request("profile", batch, outdir, list(modes), reps)[0]
            report: dict[str, Any] = msg[3]
            return report

    def stats(self) -> list[dict[str, Any]]:
        """Each rank's compile times and device memory peaks."""
        with self._lock:
            msgs = self._request("stats", answer="stats", n=self.tp)
            out: list[dict[str, Any]] = [m[3] for m in msgs]
        return sorted(out, key=lambda d: d["rank"])

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if hasattr(self, "_queued"):
            with self._queued:
                # Requests still queued, and those in the packer's running pass, fail now (the
                # pass's own result, if it comes, is dropped); the packer thread exits.
                for w in [*self._queue, *self._inflight]:
                    if not w.done.is_set():
                        w.fail(self._closed_error())
                self._queue = []
                self._queued.notify_all()
        if hasattr(self, "_conns"):
            try:
                self._send(("stop",))
            except (OSError, ValueError):  # a rank already gone
                pass
        # A rank blocked in a collective doesn't read the stop message and may not end on SIGTERM.
        # The ranks share each wait, however many are blocked.
        procs = getattr(self, "_procs", [])
        if not self._broken:
            _join(procs, STOP_S)
        for end in ("terminate", "kill"):
            for p in procs:
                if p.is_alive():
                    getattr(p, end)()
            _join(procs, KILL_S)
        if d := getattr(self, "_store_dir", None):
            shutil.rmtree(d, ignore_errors=True)


def _warm_shape(spec: str) -> tuple[int, int, int]:
    s, qt, nq = (int(x) for x in spec.split(":"))
    return s, qt, nq


def _image_processor(path: str) -> Any:
    """Gemma 4's PIL image processor, or the 12B's (Gemma4Unified), which exists only on
    torchvision."""
    import transformers

    if transformers.AutoConfig.from_pretrained(path).model_type == "gemma4_unified":
        return transformers.Gemma4UnifiedImageProcessor.from_pretrained(path)
    return transformers.Gemma4ImageProcessorPil.from_pretrained(path)


def default_tp(path: str) -> int:
    """64 NeuronCores for a mixture of experts (26B-A4B: each rank runs its experts on every token,
    so more ranks do less each), 8 for a checkpoint of at most 18 GB of safetensors (E2B), else 16
    (the 31B)."""
    import transformers

    text = transformers.AutoConfig.from_pretrained(path).get_text_config()
    if getattr(text, "enable_moe_block", False):
        return 64
    files = [f for f in os.listdir(path) if f.endswith(".safetensors")]
    size = sum(os.path.getsize(os.path.join(path, f)) for f in files)
    return 8 if size <= 18e9 else _DEFAULT_TP


def load_backend(
    path: str, *, tp: int | None = None, compile: bool | None = None, max_length: int = 32768
) -> NeuronBackend:
    """The model checkpoint in directory `path` on `tp` NeuronCores (STRANDS_NEURON_TP; by
    default 64 for a mixture of experts, 8 for checkpoints up to 18 GB, else 16), compiled unless
    STRANDS_NEURON_EAGER=1."""
    tp = tp or int(os.environ.get("STRANDS_NEURON_TP", 0)) or default_tp(path)
    if compile is None:
        compile = os.environ.get("STRANDS_NEURON_EAGER", "0") != "1"
    opts: dict[str, Any] = {}
    if v := os.environ.get("STRANDS_NEURON_JOINT_MAX"):
        opts["joint_max"] = int(v)
    if v := os.environ.get("STRANDS_NEURON_NKI_STATE"):
        opts["nki_state"] = v == "1"
    if v := os.environ.get("STRANDS_NEURON_NKI_JOINT"):
        opts["nki_joint"] = v == "1"
    # The state-key ladder (STRANDS_NEURON_NKI_STATE_KEYS: "512,4096"; "" or 0 for none), by
    # default NKI_STATE_KEYS's for this checkpoint at this LNC and TP. The LNC read here is the
    # variable's (2 when unset, as on trn2).
    v = os.environ.get("STRANDS_NEURON_NKI_STATE_KEYS")
    if v is None:
        lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
        opts["nki_state_keys"] = NKI_STATE_KEYS.get((lnc, tp), {}).get(base_model(path) or "", ())
    else:
        opts["nki_state_keys"] = tuple(int(c) for c in v.split(",") if c.strip() and int(c))
    if v := os.environ.get("STRANDS_NEURON_NKI_JOINT_MIN"):
        opts["nki_joint_min"] = int(v)
    else:
        base = base_model(path)
        if base in NKI_JOINT_MIN:
            opts["nki_joint_min"] = NKI_JOINT_MIN[base]
        by_lnc = {n: t[base] for n, t in NKI_JOINT_MIN_BY_LNC.items() if base in t}
        if by_lnc and "nki_joint" not in opts:  # STRANDS_NEURON_NKI_JOINT set: it decides
            opts["nki_joint_min_by_lnc"] = by_lnc
        if base in NKI_JOINT_MIN_TILE_SPLIT:
            opts["nki_joint_min_tile_split"] = NKI_JOINT_MIN_TILE_SPLIT[base]
    if v := os.environ.get("STRANDS_NEURON_LAYERS_PER_GRAPH"):
        opts["layers_per_graph"] = int(v)
    # With more ranks than query heads, the ranks of a head split its tokens in the joint pass's
    # torch attention (neuron_model.Rank.q_split): on by default for the checkpoints in MEASURED.
    opts["attn_row_split"] = (
        os.environ.get(
            "STRANDS_NEURON_ATTN_ROW_SPLIT",
            "1" if measured_default(path, "attn_row_split") else "0",
        )
        == "1"
    )
    if v := os.environ.get("STRANDS_NEURON_ATTN_ROW_SPLIT_MIN"):
        opts["attn_row_split_min"] = int(v)
    if os.environ.get("STRANDS_NEURON_MLP_KERNEL") == "1":
        opts["mlp_kernel"] = True
    if v := os.environ.get("STRANDS_NEURON_MLP_KERNEL_MIN"):
        opts["mlp_kernel_min"] = int(v)
    # Each rank's glibc mmap threshold (neuron_model._host_malloc): 1 MiB unless set (also the
    # NeuronBackend default); 0 leaves glibc's default.
    if v := os.environ.get("STRANDS_NEURON_MMAP_THRESHOLD"):
        opts["mmap_threshold"] = mmap_threshold(v)
    if v := os.environ.get("STRANDS_NEURON_THREADS"):
        opts["threads"] = int(v)
    if v := os.environ.get("STRANDS_NEURON_HOST_BLAS_THREADS"):
        opts["host_blas_threads"] = int(v)
    if v := os.environ.get("STRANDS_NEURON_MOE_ROUTED"):
        opts["moe_routed_min"] = int(v)
    # ...except from this many ranks (STRANDS_NEURON_MOE_ROUTED_MAX_WORLD; 0, the default: no
    # limit), for a layout where the dense-masked experts are faster at every length.
    w = int(os.environ.get("STRANDS_NEURON_MOE_ROUTED_MAX_WORLD", ROUTED_MAX_WORLD))
    if w:
        opts["moe_routed_max_world"] = w
    # Experts placed over the ranks by measured load (neuron_model.expert_placement):
    # STRANDS_NEURON_EXPERT_LOAD names a JSON file of each layer's per-expert token shares
    # (tools/neuron/expert_load.py writes one); "" or unset: contiguous ranges.
    if v := os.environ.get("STRANDS_NEURON_EXPERT_LOAD"):
        opts["expert_load"] = read_expert_load(v)
        # ...and this many more expert slots per rank, for parts of the busiest experts
        # (neuron_model.expert_slots): where a rank holds few experts, one busy expert is most of
        # its load, and only splitting it evens the ranks out.
        if v := os.environ.get("STRANDS_NEURON_EXPERT_SPLIT"):
            opts["expert_split"] = int(v)
        # ...on passes of at least this many tokens; shorter ones run each expert whole on the
        # rank holding its first part (neuron_model.expert_slots); 0: every pass split.
        opts["expert_split_min"] = int(
            os.environ.get("STRANDS_NEURON_EXPERT_SPLIT_MIN", EXPERT_SPLIT_MIN)
        )
    # A mixture of experts' layers gather one normed copy of the rows instead of the two
    # pre-feed-forward norms' (neuron_model._ffn_moe): on by default where measured.
    opts["moe_gather_once"] = (
        os.environ.get(
            "STRANDS_NEURON_MOE_GATHER_ONCE",
            "1" if measured_default(path, "moe_gather_once") else "0",
        )
        == "1"
    )
    # STRANDS_NEURON_PORT (the old process-group port) is ignored: the ranks meet through a file.
    if v := os.environ.get("STRANDS_NEURON_VISION"):
        opts["vision"] = v == "1"
    if os.environ.get("STRANDS_NEURON_BUCKETS", "default") == "fine":
        opts["fine_buckets"] = True
    # Cross-request packing, on by default for the checkpoints it was measured on (MEASURED): up
    # to 8 queued requests (4,096 tokens together; the 31B 2,048, PACK_MAX_TOKENS) share a device
    # pass, taking what is queued (no wait). One trn2 device, 26B-A4B, JevBench 1 q at 8
    # closed-loop clients: +49 % (LNC=1 TP8), +51 % (LNC=2 TP4); Typed +43 %; 1-2 clients and
    # 30-question requests unchanged. STRANDS_NEURON_MAX_REQUESTS_PER_PASS=1 turns it off, 8 on.
    k = 8 if measured_default(path, "packing") else 1
    opts["max_requests_per_pass"] = int(os.environ.get("STRANDS_NEURON_MAX_REQUESTS_PER_PASS", k))
    if v := os.environ.get("STRANDS_NEURON_PACK_MAX_TOKENS"):
        opts["pack_max_tokens"] = int(v)
    elif (base := base_model(path)) in PACK_MAX_TOKENS:
        opts["pack_max_tokens"] = PACK_MAX_TOKENS[base]
    if v := os.environ.get("STRANDS_NEURON_PACK_WAIT_MS"):
        opts["pack_wait_ms"] = float(v)
    env: dict[str, str] = {}
    if v := os.environ.get("STRANDS_NEURON_CORES"):  # such as 16-31: rank r takes the r-th
        env["NEURON_RT_VISIBLE_CORES"] = v
    # The compiler's flags: NEURON_CC_FLAGS wins; else STRANDS_NEURON_CC_FLAGS ("" for none);
    # else the checkpoint's own at this LNC (COMPILER_FLAGS_BY_LNC, then COMPILER_FLAGS); else,
    # with STRANDS_NEURON_CC_OVERLAP=1, the collective/compute overlap alone (opt-in elsewhere: on
    # SDK 2.33 it didn't compile the split pass's graphs, NCC_IBTN175).
    if "NEURON_CC_FLAGS" not in os.environ:
        flags = os.environ.get("STRANDS_NEURON_CC_FLAGS")
        if flags is None:
            base, lnc = base_model(path) or "", int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
            flags = COMPILER_FLAGS_BY_LNC.get(lnc, {}).get(base, COMPILER_FLAGS.get(base, ""))
            if not flags and os.environ.get("STRANDS_NEURON_CC_OVERLAP") == "1":
                flags = CC_FLAGS
        if flags:
            env["NEURON_CC_FLAGS"] = flags
    opts["env"] = env
    backend = NeuronBackend(path, tp=tp, compile=compile, max_length=max_length, opts=opts)
    # Compile (or load from the NEFF cache) the common buckets before the first request:
    # STRANDS_NEURON_WARM is "state:questions' tokens:questions,..." or "none".
    warm = os.environ.get("STRANDS_NEURON_WARM", "default")
    if compile and warm != "none":
        shapes: Sequence[tuple[int, int, int]] = WARM
        if warm != "default":
            shapes = [_warm_shape(w) for w in warm.split(",")]
        shapes = [w for w in shapes if w[0] + w[1] // max(1, w[2]) <= max_length]
        backend.warm_s = backend.warm(shapes)
    # Packed passes reach every bucket up to the pack budget, so with packing on those are warmed
    # too: STRANDS_NEURON_PACK_WARM=1 / 0 forces it on / off; by default it follows
    # STRANDS_NEURON_WARM (none: off).
    pack_warm = os.environ.get("STRANDS_NEURON_PACK_WARM", "0" if warm == "none" else "1")
    if compile and backend.max_requests_per_pass > 1 and pack_warm == "1":
        backend.warm_s.update(backend.warm_packed())
    return backend
