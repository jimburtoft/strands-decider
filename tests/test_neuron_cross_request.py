"""Cross-request packing in the Neuron backend (STRANDS_NEURON_MAX_REQUESTS_PER_PASS): several
requests' joint passes in one device pass (neuron.pack_many). Each question still sees only its
own request's state and itself, at its own positions, so its row is what it is alone. Host-only:
the masks and grouping in numpy, the decoder (neuron_model.Rank) on the CPU in float32 on tiny
random checkpoints, and the backend's queue with a stand-in for the ranks. No NeuronCore."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from strands_decider.backends.neuron import pack_joint, pack_many, pass_groups
from strands_decider.backends.neuron_model import STATE
from strands_decider.core import attention_mask


def _joint_allowed(b: dict) -> np.ndarray:
    """neuron_model.decoder_layer's joint mask (packed or not), in numpy."""
    qid, seg = b["qid"], b["state_valid"]
    own = seg[:, None] == seg[None, :]
    return ((qid[None, :] <= STATE) & own) | ((qid[:, None] == qid[None, :]) & (qid[None, :] >= 0))


def _requests(seed: int = 0) -> list[tuple[list[int], list[list[int]]]]:
    rng = np.random.default_rng(seed)
    out = []
    for s, qs in ((37, (5, 1, 12)), (3, (9,)), (60, (2, 30))):
        out.append(
            (
                [int(x) for x in rng.integers(10, 1000, s)],
                [[int(x) for x in rng.integers(10, 1000, n)] for n in qs],
            )
        )
    return out


def test_one_request_packs_as_pack_joint() -> None:
    (state, qs), *_ = _requests()
    a, b = pack_many([(state, qs)], pad_id=0), pack_joint(state, qs, pad_id=0)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_each_question_sees_its_own_request_only() -> None:
    reqs = _requests()
    b = pack_many(reqs, pad_id=0)
    allowed = _joint_allowed(b)
    n = allowed.shape[0]
    off = g = 0
    for state, qs in reqs:
        s = len(state)
        state_idx = off + np.arange(s)
        q0 = off + s
        for q in qs:
            q_idx = q0 + np.arange(len(q))
            idx = np.concatenate([state_idx, q_idx])
            np.testing.assert_array_equal(allowed[np.ix_(idx, idx)], attention_mask(s, s + len(q)))
            others = np.setdiff1d(np.arange(n), idx)
            assert not allowed[np.ix_(q_idx, others)].any()
            np.testing.assert_array_equal(b["ids"][idx], state + q)
            np.testing.assert_array_equal(b["positions"][idx], np.arange(s + len(q)))
            assert b["rows"][g] == q_idx[-1]
            q0 += len(q)
            g += 1
        # A state sees only itself.
        assert not allowed[np.ix_(state_idx, np.setdiff1d(np.arange(n), state_idx))].any()
        off = q0
    assert int(b["questions"]) == g
    # Padding rows see request 0's state, so no row is fully masked.
    assert allowed[off:].any(axis=1).all()


def test_pass_groups_respect_every_limit() -> None:
    sizes = [(100, 1), (100, 1), (100, 1), (3000, 30), (100, 1), (5000, 1)]
    assert pass_groups(sizes, 2, 4096, 128) == [[0, 1], [2, 3], [4], [5]]
    assert pass_groups(sizes, 8, 4096, 128) == [[0, 1, 2, 3, 4], [5]]
    assert pass_groups(sizes, 8, 3000, 128) == [[0, 1, 2], [3], [4], [5]]
    assert pass_groups(sizes, 8, 10_000, 31) == [[0, 1, 2], [3, 4], [5]]
    assert pass_groups(sizes, 1, 4096, 128) == [[i] for i in range(6)]


def test_tables_bound_each_row_to_its_own_state() -> None:
    from strands_decider.backends.neuron_attn_nki import KT, P, batch_tables

    rng = np.random.default_rng(3)
    reqs = [
        ([int(x) for x in rng.integers(10, 999, s)], [[1] * n for n in qs])
        for s, qs in ((700, (5, 140)), (20, (600,)), (900, (1, 1, 30)))
    ]
    b = pack_many(reqs, pad_id=0)
    qid = b["qid"]
    rows, tiles, s = batch_tables(qid, 0, b["state_valid"])
    n = len(qid)
    key = np.arange(n)[None, :]
    r = rows[:n]
    got = ((key >= r[:, 0:1]) & (key < r[:, 1:2])) | ((key >= r[:, 2:3]) & (key < r[:, 3:4]))
    np.testing.assert_array_equal(got, _joint_allowed(b))
    assert float(s[0]) == sum(len(x) for x, _ in reqs)
    # attention_cte runs over all T keys of the pass (strands_attention's state_keys 0), each
    # row bounded to its own request's state by rows[:, 0:2]: that bound, not a shorter key range,
    # is what keeps other requests' states, the questions and the padding out of its softmax. The
    # question key tiles still cover each query tile's rows' question keys.
    for i in range(rows.shape[0] // P):
        q = rows[i * P : (i + 1) * P]
        q = q[q[:, 3] > q[:, 2]]
        lo, hi = tiles[0, 2 * i], tiles[0, 2 * i + 1]
        if len(q):
            assert lo * KT <= q[:, 2].min() and hi * KT >= q[:, 3].max()


def test_unpacked_tables_are_unchanged() -> None:
    """One request: the same tables as before cross-request packing (rows (0, S, qs, qe))."""
    from strands_decider.backends.neuron_attn_nki import batch_tables

    (state, qs), *_ = _requests()
    b = pack_joint(state, qs, pad_id=0)
    rows, _, s = batch_tables(b["qid"], 0, b["state_valid"])
    assert (rows[:, 0] == 0).all() and (rows[:, 1] == len(state)).all()
    assert float(s[0]) == len(state)


torch = pytest.importorskip("torch")


@pytest.mark.parametrize("moe", [True, False])
def test_packed_rows_equal_each_requests_own_pass(tmp_path, moe: bool) -> None:
    """The decoder on the CPU in float32: three requests in one packed pass give each question
    the row its request's own pass gives it, and the row transformers gives its own prompt."""
    pytest.importorskip("transformers")
    from test_neuron_moe import _reference_rows, _tiny_checkpoint

    from strands_decider.backends.neuron_model import Rank

    model = _tiny_checkpoint(tmp_path, moe=moe)
    rng = np.random.default_rng(1)
    reqs = [
        (
            [int(x) for x in rng.integers(1, 512, s)],
            [[int(x) for x in rng.integers(1, 512, n)] for n in qs],
        )
        for s, qs in ((23, (5, 1, 9)), (4, (7,)), (31, (2, 12)))
    ]
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 1024}
    with torch.no_grad():
        rank = Rank(str(tmp_path), 1, 0, opts)
        packed, _ = rank.forward(pack_many(reqs, pad_id=0))
        off = 0
        for state, qs in reqs:
            alone, _ = rank.forward(pack_joint(state, qs, pad_id=0))
            np.testing.assert_allclose(
                packed[off : off + len(qs)], alone[: len(qs)], rtol=2e-5, atol=2e-5
            )
            ref = _reference_rows(model, state, qs)
            np.testing.assert_allclose(packed[off : off + len(qs)], ref, rtol=2e-4, atol=2e-4)
            off += len(qs)


@pytest.mark.parametrize("layout", ["31B", "26B-A4B", "E2B", "E4B", "12B"])
def test_packed_rows_equal_each_requests_own_pass_on_every_layout(tmp_path, layout: str) -> None:
    """The same on each checkpoint's design (test_backend_neuron.LAYOUTS): the E2B's and E4B's
    KV-shared layers run on the read rows only, and each row must see its own request's state
    there too, not request 0's; the 12B is Gemma4Unified's text model."""
    import json

    from decision_support import model_checkpoint
    from safetensors import safe_open
    from test_backend_neuron import LAYOUTS

    from strands_decider.backends.neuron_model import Rank
    from strands_decider.backends.transformers import load_backend

    spec = LAYOUTS[layout]
    path = model_checkpoint(tmp_path / "ckpt", spec["kind"], text=spec["text"])
    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        names = list(f.keys())
    index = {"weight_map": dict.fromkeys(names, "model.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    rng = np.random.default_rng(1)
    reqs = [
        (
            [int(x) for x in rng.integers(10, 200, s)],
            [[int(x) for x in rng.integers(10, 200, n)] for n in qs],
        )
        for s, qs in ((23, (5, 1, 9)), (4, (7,)), (31, (2, 12)))
    ]
    cpu = load_backend(str(path), dtype="float32", reuse_state=False)
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 1024}
    with torch.no_grad():
        rank = Rank(str(path), 1, 0, opts)
        packed, _ = rank.forward(pack_many(reqs, pad_id=0))
        off = 0
        for state, qs in reqs:
            alone, _ = rank.forward(pack_joint(state, qs, pad_id=0))
            np.testing.assert_allclose(
                packed[off : off + len(qs)], alone[: len(qs)], rtol=2e-5, atol=2e-5
            )
            ref = cpu.forward(state, qs)
            scale = max(1.0, float(np.abs(ref).max()))
            assert float(np.abs(packed[off : off + len(qs)] - ref).max()) / scale < 2e-4
            off += len(qs)


class _FakeBackend:
    """A NeuronBackend without ranks: _run returns each packed question's row as the sum of
    its request's state ids and its own ids (what the question would see alone), and records the
    passes."""

    def __new__(cls, **opts):
        from strands_decider.backends.neuron import NeuronBackend

        b = NeuronBackend.__new__(NeuronBackend)
        b.pad_id, b.joint_max = 0, 4096
        from strands_decider.backends.neuron import QUESTION_BUCKETS, ROW_BUCKETS, TOKEN_BUCKETS

        b.question_buckets, b.row_buckets, b.token_buckets = (
            QUESTION_BUCKETS,
            ROW_BUCKETS,
            TOKEN_BUCKETS,
        )
        b.max_requests_per_pass = opts.get("k", 4)
        b.pack_max_tokens = opts.get("tokens", 4096)
        b.pack_wait_s = opts.get("wait", 0.0)
        b.pack_min_queue = opts.get("min_queue", 2)
        b._queue, b._queued, b._packer = [], threading.Condition(), None
        b.pack_stats = {"passes": 0, "requests": 0, "max_requests": 0}
        b._lock, b._req, b.last_timings = threading.Lock(), 0, {}
        b.applies_readout, b.image_processor = False, None
        b.calls = []

        def run(batch):
            b.calls.append(batch)
            time.sleep(opts.get("pass_s", 0.0))
            ids, qid, seg = batch["ids"], batch["qid"], batch["state_valid"]
            nq = int(batch["questions"])
            out = np.zeros((len(batch["rows"]), 2), dtype=np.float32)
            for g in range(nq):
                (tok,) = np.nonzero(qid == g)[:1]
                r = seg[tok[0]]
                out[g] = (ids[qid == r].sum(), ids[tok].sum())
            return out, {}

        b._run = run
        return b


def _want(state, qs):
    return np.array([[sum(state), sum(q)] for q in qs], dtype=np.float32)


def test_forward_many_packs_and_answers_each_request() -> None:
    b = _FakeBackend(k=2)
    reqs = _requests()
    out = b.forward_many(reqs)
    assert len(b.calls) == 2  # [0, 1], [2]
    for (state, qs), got in zip(reqs, out, strict=True):
        np.testing.assert_array_equal(got, _want(state, qs))


def test_concurrent_forwards_share_passes() -> None:
    """Eight threads at once with K = 4: the packer drains the queue in shared passes, and each
    caller gets its own rows."""
    b = _FakeBackend(k=4, pass_s=0.05)
    rng = np.random.default_rng(5)
    reqs = [
        ([int(x) for x in rng.integers(1, 99, 20)], [[int(x) for x in rng.integers(1, 99, 4)]])
        for _ in range(8)
    ]
    got: dict[int, np.ndarray] = {}

    def call(i):
        got[i] = b.forward(*reqs[i])

    th = [threading.Thread(target=call, args=(i,)) for i in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for i, (state, qs) in enumerate(reqs):
        np.testing.assert_array_equal(got[i], _want(state, qs))
    assert len(b.calls) < 8 and b.pack_stats["requests"] == 8
    assert b.pack_stats["max_requests"] <= 4
    b._closed = True


def test_a_shallow_queue_runs_its_head_alone() -> None:
    """With pack_min_queue 4, a pass takes several requests only once 4 are queued: fewer run
    one per pass (the same answers either way)."""
    b = _FakeBackend(k=8, min_queue=4, pass_s=0.05)
    reqs = _requests()[:3]
    got: dict = {}
    th = [
        threading.Thread(target=lambda i=i: got.__setitem__(i, b.forward(*reqs[i])))
        for i in range(3)
    ]
    for t in th:
        t.start()
        time.sleep(0.01)
    for t in th:
        t.join()
    for i, (s, qs) in enumerate(reqs):
        np.testing.assert_array_equal(got[i], _want(s, qs))
    assert b.pack_stats["max_requests"] == 1
    b2 = _FakeBackend(k=8, min_queue=2, pass_s=0.05)
    th = [threading.Thread(target=lambda i=i: b2.forward(*reqs[i])) for i in range(3)]
    for t in th:
        t.start()
        time.sleep(0.01)
    for t in th:
        t.join()
    assert b2.pack_stats["max_requests"] >= 2


def test_errors_reach_every_caller_in_the_pass() -> None:
    b = _FakeBackend(k=4)

    def boom(batch):
        raise RuntimeError("rank failed")

    b._run = boom
    with pytest.raises(RuntimeError, match="rank failed"):
        b.forward([1, 2, 3], [[4]])
    b._closed = True


def test_k1_and_long_requests_do_not_queue() -> None:
    """K = 1 (packing off) and requests over the token budget take forward's own path."""
    b = _FakeBackend(k=1)
    assert not (b.max_requests_per_pass > 1)
    b2 = _FakeBackend(k=4, tokens=64)
    assert not b2._packable([1] * 60, [[1] * 10])
    assert b2._packable([1] * 40, [[1] * 10])
    assert not b2._packable([1] * 5000, [[1]])


def test_a_queued_request_gives_up_at_its_deadline() -> None:
    """A request that no packed pass takes before its deadline (the engine's --queue-timeout)
    leaves the queue with EngineBusy (503), and the one already in a pass still gets its rows."""
    from strands_decider.refusals import EngineBusy

    b = _FakeBackend(k=1 + 1, tokens=64, pass_s=0.5)
    first: dict = {}
    t = threading.Thread(target=lambda: first.setdefault("rows", b.forward([1] * 40, [[2] * 10])))
    t.start()
    time.sleep(0.1)  # the first request's pass is running
    t0 = time.monotonic()
    with pytest.raises(EngineBusy):
        b.forward([3] * 40, [[4] * 10], deadline=time.monotonic() + 0.1)
    assert time.monotonic() - t0 < 0.4 and not b._queue
    t.join()
    np.testing.assert_array_equal(first["rows"], _want([1] * 40, [[2] * 10]))
    b._closed = True


def test_the_device_lock_is_waited_for_until_the_deadline() -> None:
    """A request that runs alone (over the packing budget) waits for the device lock until its
    deadline, then EngineBusy."""
    from strands_decider.refusals import EngineBusy

    b = _FakeBackend(k=4, tokens=64)
    b.joint_max, b.question_buckets, b.row_buckets, b.token_buckets = 4096, (4096,), (8,), (8192,)
    b.state_buckets = (8192,)
    b._pack = lambda state, qs: {"ids": np.zeros(1)}
    b._lock.acquire()  # another pass holds the device
    try:
        with pytest.raises(EngineBusy):
            b.forward([1] * 100, [[2] * 10], deadline=time.monotonic() + 0.05)
    finally:
        b._lock.release()
    b._closed = True


def test_close_fails_queued_and_new_requests() -> None:
    """After close(), requests still queued and new ones fail at once instead of waiting for a
    packer thread that has exited."""
    b = _FakeBackend(k=4, pass_s=0.3)
    errors: dict = {}

    def call(i):
        try:
            b.forward([i + 1] * 20, [[i + 2] * 4])
        except RuntimeError as e:
            errors[i] = str(e)

    th = [threading.Thread(target=call, args=(i,)) for i in range(6)]
    for t in th:
        t.start()
        time.sleep(0.02)
    time.sleep(0.05)
    b.close()
    for t in th:
        t.join(timeout=5)
        assert not t.is_alive()
    assert errors and all("closed" in e for e in errors.values())
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="closed"):
        b.forward([1] * 20, [[2] * 4])
    with pytest.raises(RuntimeError, match="closed"):
        b.forward([1] * 5000, [[2]])  # the unpacked path too
    assert time.monotonic() - t0 < 0.5


def test_pack_many_needs_a_state_token_per_request() -> None:
    """A request with an empty state would get no state keys of its own (and request 0's in the
    tables): pack_many refuses it, and such a request is never queued for packing."""
    with pytest.raises(ValueError, match="state token"):
        pack_many([([1, 2], [[3]]), ([], [[4]])], pad_id=0)
    with pytest.raises(ValueError, match="state token"):
        pack_many([([1, 2], [])], pad_id=0)
    assert not _FakeBackend(k=4)._packable([], [[1]])


def test_the_engine_passes_its_queue_timeout_as_the_deadline(tmp_path) -> None:
    """DecisionEngine gives a backend that takes a deadline (the Neuron backend) its request's
    --queue-timeout, so a request waiting behind the device gets 503 (EngineBusy) in time."""
    pytest.importorskip("transformers")
    from decision_support import model_checkpoint

    from strands_decider.core import DecisionConfig, Request, load_readout, load_tokenizer
    from strands_decider.decision import DecisionEngine
    from strands_decider.refusals import EngineBusy

    path = model_checkpoint(tmp_path / "ckpt")
    seen: dict = {}

    class _Slow:
        takes_deadline, takes_images, applies_readout = True, False, False

        def forward(self, state, questions, images=(), deadline=None):
            seen["left"] = deadline - time.monotonic()
            raise EngineBusy("busy")

        def describe(self):
            return {"backend": "x", "device": "x", "dtype": "x"}

    engine = DecisionEngine(
        _Slow(),
        load_tokenizer(str(path)),
        DecisionConfig.load(str(path)),
        load_readout(str(path)),
        model_name="x",
        queue_timeout=7.0,
    )
    from decision_support import request

    with pytest.raises(EngineBusy):
        engine.evaluate(Request.model_validate(request()))
    assert 6.0 < seen["left"] <= 7.0
