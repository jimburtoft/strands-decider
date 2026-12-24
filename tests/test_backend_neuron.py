"""The Neuron backend on Trainium, on tiny random-weight checkpoints (tests/decision_support.py)
compared with the transformers backend on the CPU; the last test needs
STRANDS_DECIDER_TEST_CHECKPOINT, a model checkpoint. Every test skips without a Neuron device
(tests/neuron_support.py); on a Trn2 instance run them with `pytest -q -m neuron`.

Each backend runs on the NeuronCores from the first one in STRANDS_NEURON_CORES (default 0),
one backend at a time: a TP=2 backend takes that core and the next.

Random weights amplify rounding: in bf16 a tiny model's hidden states move by about 0.1 of
their scale on the CPU alone. So a bf16 result is held to twice the CPU's own bf16 error on the
same prompt, not to a fixed bound, and float32 is held to a fixed one.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
from neuron_support import (
    REAL,
    is_loopback,
    listeners,
    needs_neuron,
    needs_real_neuron,
    process_tree,
)

from decision_support import (  # isort: skip
    GEMMA4,
    GEMMA4_VISION,
    UNIFIED,
    image_b64,
    model_checkpoint,
    request,
)

from strands_decider.backends.neuron import NeuronBackend, pack_joint
from strands_decider.backends.transformers import load_backend
from strands_decider.core import (
    NO_VISION,
    DecisionConfig,
    Request,
    load_readout,
    load_tokenizer,
    question_probabilities,
    render,
)
from strands_decider.decision import load_decision_engine

pytestmark = needs_neuron

_ROPE = {
    "full_attention": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "proportional",
    },
    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
}
# One entry per model: the checkpoint kind and the decoder settings that give a tiny model that
# model's design. The vocabulary splits over the ranks (the real one is 262,144).
LAYOUTS = {
    # 31B: full layers whose values are their keys (attention_k_eq_v) with proportional RoPE on a
    # quarter of their 512-wide heads; sliding layers with 256-wide heads; fewer key/value heads
    # on the full layers (here 1, replicated over two ranks) than on the sliding ones.
    "31B": {
        "kind": GEMMA4_VISION,
        "text": {
            "vocab_size": 262144,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "rope_parameters": _ROPE,
        },
    },
    # 26B-A4B: the 31B's attention plus a mixture of experts beside every layer's dense MLP
    # (here 4 experts, top 2), split over the ranks by expert.
    "26B-A4B": {
        "kind": GEMMA4_VISION,
        "text": {
            "vocab_size": 262144,
            "hidden_size": 256,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "rope_parameters": _ROPE,
            "enable_moe_block": True,
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 64,
        },
    },
    # E2B: per-layer input embeddings, and KV-shared layers (here the last two of four) that
    # reuse the keys and values of the last earlier layer of their type, run on the read rows
    # only and have double-wide MLPs; one key/value head, separate v_proj on full layers.
    "E2B": {
        "kind": GEMMA4,
        "text": {
            "vocab_size": 262144,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 16,
            "use_double_wide_mlp": True,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": False,
            "rope_parameters": _ROPE,
        },
    },
    # E4B: per-layer input embeddings and KV-shared layers like E2B, but two key/value heads
    # (one per rank at TP=2), MLPs of one width, and more layers before the shared ones (here
    # four, so each type's producer is an earlier layer than the first shared one).
    "E4B": {
        "kind": GEMMA4,
        "text": {
            "vocab_size": 262144,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 6,
            "layer_types": ["sliding_attention", "full_attention"] * 3,
            "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 16,
            "use_double_wide_mlp": False,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": False,
            "rope_parameters": _ROPE,
        },
    },
    # 12B: Gemma4Unified's text model, dense; 16 query heads over 8 key/value heads on the sliding
    # layers (here 4 over 2) and one replicated key/value head on the full ones, keys as values.
    "12B": {
        "kind": UNIFIED,
        "text": {
            "vocab_size": 262144,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "rope_parameters": _ROPE,
        },
    },
}
FLOAT32 = 5e-3  # float32 on the device against float32 on the CPU (4.3e-4 on the CPU alone)
SAME = 1e-3  # one device graph, the same token positions: only masked keys differ
FIRST_CORE = int((os.environ.get("STRANDS_NEURON_CORES") or "0").split("-")[0].split(",")[0])
NKI_MIN = 128  # the neuron fixture's nki_joint_min: every bf16 pass takes NKI joint attention
IMAGES = [image_b64(64, 48)]


def _rel(ref, got) -> float:
    """The largest difference, relative to the reference's scale."""
    ref, got = np.asarray(ref, np.float64), np.asarray(got, np.float64)
    return float(np.abs(ref - got).max()) / max(1.0, float(np.abs(ref).max()))


def _bf16_bound(cpu, state, questions) -> float:
    """Twice the CPU's own bf16 error on this prompt, and at least 0.05."""
    truth = cpu["float32"].forward(state, questions)
    return max(0.05, 2 * _rel(truth, cpu["bfloat16"].forward(state, questions)))


class _Devices:
    """The one backend (or engine) alive on the NeuronCores, by key: asking for another closes it."""

    def __init__(self):
        self.key, self.obj, self.close = None, None, None

    def get(self, key, make):
        if key != self.key:
            self.release()
            self.obj, self.close = make()
            self.key = key
        return self.obj

    def release(self):
        if self.close is not None:
            self.close()
        self.key, self.obj, self.close = None, None, None


@pytest.fixture(scope="module")
def devices():
    d = _Devices()
    yield d
    d.release()


@pytest.fixture(scope="module", params=list(LAYOUTS))
def layout(request):
    return request.param


@pytest.fixture(scope="module")
def ckpt(layout, tmp_path_factory) -> Path:
    spec = LAYOUTS[layout]
    path = model_checkpoint(
        tmp_path_factory.mktemp(layout) / "ckpt", spec["kind"], text=spec["text"]
    )
    # The backend reads a sharded checkpoint's index; save_pretrained wrote one file.
    from safetensors import safe_open

    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        names = list(f.keys())
    if spec["text"].get("enable_moe_block"):
        # A random router's logits are about 0.02 apart, so its top-k is a coin flip that any
        # rounding turns over; a trained router is decisive. Scaled so the logits' spread is ~1.
        from safetensors.torch import load_file, save_file

        weights = load_file(str(path / "model.safetensors"))
        for name in names:
            if name.endswith("router.proj.weight"):
                weights[name] = weights[name] * 50
        save_file(weights, str(path / "model.safetensors"), metadata={"format": "pt"})
    index = {"weight_map": dict.fromkeys(names, "model.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


@pytest.fixture(scope="module")
def cpu(ckpt):
    """The transformers backend on the CPU, a full pass per question, by dtype."""
    return {
        dt: load_backend(str(ckpt), dtype=dt, reuse_state=False) for dt in ("float32", "bfloat16")
    }


@pytest.fixture(scope="module")
def neuron(ckpt, devices):
    """neuron(tp=1, dtype="bfloat16", **opts): a NeuronBackend that returns hidden states."""

    def get(tp: int = 1, dtype: str = "bfloat16", **opts):
        cores = str(FIRST_CORE) if tp == 1 else f"{FIRST_CORE}-{FIRST_CORE + tp - 1}"
        env = {"NEURON_RT_VISIBLE_CORES": cores}
        if dtype == "float32":
            env["NEURON_CC_FLAGS"] = "--auto-cast=none"  # no float32 matmul in bf16
        # The tiny checkpoints' base model is none of the measured ones (neuron.MEASURED), so the
        # features those turn on by default are set here, as the measured checkpoints get them.
        # NKI joint attention from the smallest bucket (128 tokens), so that these short prompts
        # take it (the default threshold is 3,072 tokens at LNC=2); bf16 only, the kernel's dtype.
        settings = {
            "env": env,
            "dtype": dtype,
            "applies_readout": False,
            "nki_joint": dtype == "bfloat16",
            "nki_joint_min": NKI_MIN,
            "vision": True,
            **opts,
        }

        def make():
            b = NeuronBackend(str(ckpt), tp=tp, max_length=2048, opts=settings)
            return b, b.close

        return devices.get((str(ckpt), tp, dtype, tuple(sorted(opts.items()))), make)

    return get


def _random_ids(path, *lengths: int, seed: int = 1) -> list[list[int]]:
    vocab, g = load_tokenizer(path).get_vocab_size(), np.random.default_rng(seed)
    return [[int(t) for t in g.integers(10, vocab - 10, n)] for n in lengths]


def _prompt(path, req: dict | None = None):
    """The state's ids and each question's, as the core renders `req`."""
    r = render(Request.model_validate(req or request()), load_tokenizer(path))
    return list(r.state_ids), [list(q.question_ids) for q in r.questions.values()]


# a ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_forward_agrees_with_the_cpu(ckpt, cpu, neuron, dtype):
    """Every question's final-norm row against the transformers backend's float32 full pass:
    the rendered request's three questions and a 65-token one, packed into one pass."""
    state, questions = _prompt(ckpt)
    questions = [*questions, *_random_ids(ckpt, 65)]
    truth = cpu["float32"].forward(state, questions)
    got = neuron(dtype=dtype).forward(state, questions)
    bound = FLOAT32 if dtype == "float32" else _bf16_bound(cpu, state, questions)
    assert _rel(truth, got) < bound, (_rel(truth, got), bound)
    if dtype == "bfloat16":
        _assert_nki_joint(neuron(dtype=dtype))


def _assert_nki_joint(backend, tiles: int | None = None) -> None:
    """Every rank's passes took the NKI joint path (stats' nki_joint_passes), with `tiles` query
    tiles per head split over the physical cores if given."""
    st = backend.stats()
    assert all(s["nki_joint_passes"] > 0 for s in st), st
    if tiles is not None:
        assert all(s["nki_tiles"] == tiles for s in st), st


def test_one_query_head_per_rank_takes_the_tile_split(ckpt, cpu, neuron):
    """Four ranks over the tiny models' four query heads: one head per rank. At LNC=2 the NKI
    kernel then splits each head's query tiles over the logical core's two physical cores
    (nki_tiles 2) rather than its heads; the rows against the CPU's float32 and one rank's."""
    from strands_decider.backends.neuron_moe_nki import lnc

    state, questions = _prompt(ckpt)
    questions = [*questions, *_random_ids(ckpt, 65, 130)]
    truth = cpu["float32"].forward(state, questions)
    bound = _bf16_bound(cpu, state, questions)
    one = neuron(tp=1).forward(state, questions)
    four = neuron(tp=4)
    got = four.forward(state, questions)
    _assert_nki_joint(four, tiles=lnc())
    assert _rel(truth, got) < bound, (_rel(truth, got), bound)
    assert _rel(one, got) < bound, (_rel(one, got), bound)


def test_a_one_file_checkpoint_needs_no_index(ckpt, neuron, devices, tmp_path):
    """The 12B ships one model.safetensors and no index: the same rows as the indexed copy."""
    one = tmp_path / "one-file"
    one.mkdir()
    for f in ckpt.iterdir():
        if f.name != "model.safetensors.index.json":
            (one / f.name).symlink_to(f)
    state, questions = _prompt(ckpt)
    indexed = neuron().forward(state, questions)
    devices.release()
    # The fixture's options (NKI joint attention from NKI_MIN, vision), so that both backends
    # take the same attention path: only the index differs.
    b = NeuronBackend(
        str(one),
        tp=1,
        max_length=2048,
        opts={
            "env": {"NEURON_RT_VISIBLE_CORES": str(FIRST_CORE)},
            "dtype": "bfloat16",
            "applies_readout": False,
            "nki_joint": True,
            "nki_joint_min": NKI_MIN,
            "vision": True,
        },
    )
    try:
        assert _rel(indexed, b.forward(state, questions)) < SAME
    finally:
        b.close()


# b ------------------------------------------------------------------------------------------


def test_each_question_is_answered_as_if_alone(ckpt, neuron):
    """A question's row alone, and first among the others in one pass: the same 128-token
    bucket and positions, so only the other questions' keys (masked) differ."""
    backend = neuron()
    state, *questions = _random_ids(ckpt, 40, 5, 9, 13, 30)
    for i, q in enumerate(questions):
        together = [q, *questions[:i], *questions[i + 1 :]]
        assert len(pack_joint(state, [q], pad_id=0)["ids"]) == len(
            pack_joint(state, together, pad_id=0)["ids"]
        )
        alone = backend.forward(state, [q])[0]
        packed = backend.forward(state, together)[0]
        assert _rel(alone, packed) < SAME, (i, _rel(alone, packed))


def test_packed_requests_are_answered_as_if_alone(ckpt, cpu, neuron):
    """Cross-request packing (max_requests_per_pass 4): three requests' questions in one pass,
    through forward_many and through concurrent forward calls. Requests that fit one 128-token
    bucket together run the same graph alone and packed (only masked keys and the request's
    offset in the bucket differ): in float32 held to SAME, which a mask that let another
    request's keys in would break. In bf16 the offset changes the softmax's summation order, and
    on a tiny random model that rounding grows layer by layer (E4B's design: 0.06 of the scale),
    so bf16 is held to twice the CPU's own bf16 error, as other graph changes are."""
    import threading

    exact = neuron(dtype="float32", max_requests_per_pass=4)
    small = [
        (s, [q1, q2])
        for s, q1, q2 in (
            _random_ids(ckpt, 20, 5, 9, seed=3),
            _random_ids(ckpt, 7, 13, 1, seed=4),
            _random_ids(ckpt, 30, 30, 2, seed=5),
        )
    ]
    assert sum(len(s) + sum(map(len, q)) for s, q in small) <= 128
    alone = [exact.forward_many([r])[0] for r in small]
    packed = exact.forward_many(small)
    assert exact.pack_stats["max_requests"] == 3
    for a, p in zip(alone, packed, strict=True):
        assert _rel(a, p) < SAME, _rel(a, p)
    backend = neuron(max_requests_per_pass=4)
    alone = [backend.forward_many([r])[0] for r in small]
    packed = backend.forward_many(small)
    assert backend.pack_stats["max_requests"] == 3
    bounds = [_bf16_bound(cpu, s, qs) for s, qs in small]
    for a, p, bound in zip(alone, packed, bounds, strict=True):
        assert _rel(a, p) < bound, (_rel(a, p), bound)
    got: dict = {}
    th = [
        threading.Thread(target=lambda i=i: got.__setitem__(i, backend.forward(*small[i])))
        for i in range(3)
    ]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for i, a in enumerate(alone):
        assert _rel(a, got[i]) < bounds[i], (i, _rel(a, got[i]), bounds[i])
    big = [
        (s, [q1, q2])
        for s, q1, q2 in (
            _random_ids(ckpt, 40, 5, 9, seed=6),
            _random_ids(ckpt, 60, 30, 2, seed=7),
        )
    ]
    packed = backend.forward_many(big)
    for (s, qs), p in zip(big, packed, strict=True):
        a = backend.forward_many([(s, qs)])[0]
        bound = _bf16_bound(cpu, s, qs)
        assert _rel(a, p) < bound, (_rel(a, p), bound)


# c ------------------------------------------------------------------------------------------


def test_the_split_pass_agrees_with_the_joint_one(ckpt, cpu, neuron):
    """A 900-token state past the joint-packing limit (lowered to 256): its state bucket runs in
    the NKI Library's attention_cte. Both passes against the CPU's float32."""
    state, questions = _prompt(ckpt)
    state = state + _random_ids(ckpt, 900 - len(state), seed=2)[0]
    truth = cpu["float32"].forward(state, questions)
    bound = _bf16_bound(cpu, state, questions)
    joint = neuron().forward(state, questions)
    split = neuron(joint_max=256).forward(state, questions)
    assert _rel(truth, joint) < bound, ("joint", _rel(truth, joint), bound)
    assert _rel(truth, split) < bound, ("split", _rel(truth, split), bound)
    assert _rel(joint, split) < bound, ("joint vs split", _rel(joint, split), bound)


# d ------------------------------------------------------------------------------------------


def test_fresh_backends_agree_bit_for_bit(ckpt, neuron, devices):
    """Fresh backends on the same checkpoint and options build the same rope tables and give the
    same rows, to the bit: the fixture's and STRANDS_NEURON_FRESH_LOADS (default 2; more to
    hunt) more at 12 host threads. A rank whose first MKL vector-math call raced
    (neuron_model.host_threads) built a cos table off by one bf16 at ~1.5 % of one thread's
    chunk, and every pass of that backend that read those positions differed (1 load in ~300 at
    4 threads; at 12, 1 in ~35 for the tables, which this compares directly). A CPU test
    (tests/test_neuron_env.py) checks that the warm-up runs; this one only spot-checks it."""
    state, questions = _prompt(ckpt)
    want = neuron().forward(state, questions)
    tables = neuron().stats()[0]["rope_md5"]
    devices.release()
    for i in range(int(os.environ.get("STRANDS_NEURON_FRESH_LOADS") or "2")):
        b = neuron(threads=12)
        got, st = b.forward(state, questions), b.stats()
        devices.release()
        assert [s["rope_md5"] for s in st] == [tables] * len(st), (i, st)
        assert np.array_equal(want, got), (i, _rel(want, got))


def test_two_ranks_agree_with_one(ckpt, cpu, neuron):
    """Tensor parallelism over two NeuronCores, sequence parallel, against one core."""
    state, questions = _prompt(ckpt)
    bound = _bf16_bound(cpu, state, questions)
    one = neuron(tp=1).forward(state, questions)
    two = neuron(tp=2).forward(state, questions)
    assert _rel(one, two) < bound, (_rel(one, two), bound)


def test_the_mlp_kernel_agrees_with_the_cpu(ckpt, cpu, neuron):
    """STRANDS_NEURON_MLP_KERNEL: nkilib's MLP kernel on every bucket (threshold 0), and the
    kernel's [2, in, out] gate/up weights on a bucket below the default threshold (two matmuls)."""
    state, questions = _prompt(ckpt)
    truth = cpu["float32"].forward(state, questions)
    bound = _bf16_bound(cpu, state, questions)
    kernel = neuron(mlp_kernel=True, mlp_kernel_min=0).forward(state, questions)
    below = neuron(mlp_kernel=True).forward(state, questions)
    assert _rel(truth, kernel) < bound, ("kernel", _rel(truth, kernel), bound)
    assert _rel(truth, below) < bound, ("below the threshold", _rel(truth, below), bound)


def test_the_ranks_listen_on_loopback_only(ckpt, neuron):
    """After a two-rank pass (the process group joined, the runtime's collectives set up),
    every listening TCP socket the ranks hold is on a loopback address."""
    state, questions = _prompt(ckpt)
    backend = neuron(tp=2)
    backend.forward(state, questions)
    pids = set().union(*(process_tree(p.pid) for p in backend._procs))
    found = listeners(pids)
    assert not [x for x in found if not is_loopback(x[0])], found


# e ------------------------------------------------------------------------------------------


def test_the_backends_readout_is_the_cores(ckpt, neuron):
    """The backend's readout of its hidden rows answers as the core's readout of the same rows,
    and a pass that applies it returns those probabilities."""
    backend = neuron()
    req = Request.model_validate(request())
    rendered = render(req, load_tokenizer(ckpt))
    state, questions = (
        list(rendered.state_ids),
        [list(q.question_ids) for q in rendered.questions.values()],
    )
    config, weight = DecisionConfig.load(str(ckpt)), load_readout(str(ckpt))
    hidden = backend.forward(state, questions)
    probs = backend.readout(hidden)
    core = question_probabilities(hidden, config, rendered, weight=weight)
    ours = question_probabilities(probs, config, rendered)
    for name in core:
        np.testing.assert_allclose(ours[name], core[name], atol=1e-6, err_msg=name)
    backend.applies_readout = True
    try:
        applied = backend.forward(state, questions)
    finally:
        backend.applies_readout = False
    np.testing.assert_allclose(applied, probs, atol=1e-6)


# f, g ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engines(ckpt, devices):
    """(Neuron engine, CPU float32 engine, CPU bf16 engine) through load_decision_engine."""

    def make():
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("STRANDS_NEURON_TP", "1")
            mp.setenv("STRANDS_NEURON_CORES", str(FIRST_CORE))
            mp.setenv("STRANDS_NEURON_WARM", "none")
            engine = load_decision_engine(str(ckpt), device="neuron")
        return engine, engine.backend.close

    def get():
        return devices.get(("engine", str(ckpt)), make)

    cpu32 = load_decision_engine(str(ckpt), device="cpu", dtype="float32")
    cpu16 = load_decision_engine(str(ckpt), device="cpu", dtype="bfloat16")
    return get, cpu32, cpu16


def test_images_are_refused_without_the_vision_tower(ckpt, neuron, engines):
    """STRANDS_NEURON_VISION=0 (opts vision False): no tower, images refused with NO_VISION."""
    backend = neuron(vision=False)
    assert not backend.takes_images
    assert backend.image_problem == NO_VISION
    rendered = render(Request.model_validate(request(IMAGES)), load_tokenizer(ckpt))
    assert rendered.images
    with pytest.raises(ValueError, match=NO_VISION):
        backend.forward(list(rendered.state_ids), [[5]], rendered.images)


def test_the_engine_refuses_images_without_the_vision_tower(ckpt, devices):
    """Through load_decision_engine with STRANDS_NEURON_VISION=0: an image request is refused
    (RequestRefused, the server's 422) with NO_VISION, before it reaches the device."""
    from strands_decider.refusals import RequestRefused

    def make():
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("STRANDS_NEURON_TP", "1")
            mp.setenv("STRANDS_NEURON_CORES", str(FIRST_CORE))
            mp.setenv("STRANDS_NEURON_WARM", "none")
            mp.setenv("STRANDS_NEURON_VISION", "0")
            engine = load_decision_engine(str(ckpt), device="neuron")
        return engine, engine.backend.close

    engine = devices.get(("engine-no-vision", str(ckpt)), make)
    assert engine.image_problem == NO_VISION
    with pytest.raises(RequestRefused, match=NO_VISION):
        engine.evaluate(Request.model_validate(request(IMAGES)))


def test_images_agree_with_the_cpu(ckpt, cpu, neuron):
    """An image request on a NeuronCore (the vision tower, then its soft tokens spliced into the
    state) within twice the CPU's own bf16 error of the CPU's float32."""
    backend = neuron()
    assert backend.takes_images and backend.image_problem is None
    rendered = render(Request.model_validate(request(IMAGES)), load_tokenizer(ckpt))
    state = list(rendered.state_ids)
    questions = [list(q.question_ids) for q in rendered.questions.values()]
    truth = cpu["float32"].forward(state, questions, rendered.images)
    bound = max(0.05, 2 * _rel(truth, cpu["bfloat16"].forward(state, questions, rendered.images)))
    got = backend.forward(state, questions, rendered.images)
    assert _rel(truth, got) < bound


def _answers(engine) -> dict:
    return engine.evaluate(Request.model_validate(request())).model_dump()["answers"]


def _distribution(answer: dict) -> dict[str, float]:
    if answer["type"] == "noul":
        return {"true": answer["noul"], "false": 1.0 - answer["noul"]}
    return answer["probabilities"]


def test_a_decision_engine_answers_as_on_the_cpu(engines):
    """`load_decision_engine(..., device="neuron")`: every answer a distribution, within twice
    the CPU's own bf16 error of the CPU's float32, and the same top choice wherever the CPU's
    float32 answer leads by more than that."""
    get, cpu32, cpu16 = engines
    ours, ref, ref16 = _answers(get()), _answers(cpu32), _answers(cpu16)
    assert set(ours) == set(ref)
    for name in ref:
        p, r, r16 = _distribution(ours[name]), _distribution(ref[name]), _distribution(ref16[name])
        assert set(p) == set(r)
        # Each answer probability is rounded to 4 decimals (core.readout), so k of them sum to
        # 1 within k * 5e-5.
        assert abs(sum(p.values()) - 1.0) <= 5e-5 * len(p) + 1e-9, (name, p)
        assert all(0.0 <= v <= 1.0 for v in p.values()), name
        keys = list(r)
        floor = max(abs(r[k] - r16[k]) for k in keys)
        bound = max(0.05, 2 * floor)
        assert max(abs(p[k] - r[k]) for k in keys) < bound, (name, p, r, bound)
        ranked = sorted(keys, key=r.get, reverse=True)
        if r[ranked[0]] - r[ranked[1]] > bound:
            assert max(keys, key=p.get) == ranked[0], (name, p, r)


# KV-shared layers and per-layer inputs (E2B) --------------------------------------------------


def _kv_shared(layout: str) -> int:
    n = int(LAYOUTS[layout]["text"].get("num_kv_shared_layers", 0))
    if not n:
        pytest.skip(f"{layout} has no KV-shared layers")
    return n


def test_kv_shared_layers_ignore_their_own_keys(layout, ckpt, neuron, devices, tmp_path):
    """A KV-shared layer's k_proj, v_proj and k_norm in the file (the E2B checkpoint holds
    them; transformers ignores them) change nothing: the backend reads only q for those layers."""
    from safetensors.torch import load_file, save_file

    n = _kv_shared(layout)
    spec = LAYOUTS[layout]["text"]
    state, questions = _prompt(ckpt)
    want = neuron().forward(state, questions)
    copy = tmp_path / "ckpt"
    copy.mkdir()
    for f in ckpt.iterdir():
        if f.name != "model.safetensors":
            (copy / f.name).write_bytes(f.read_bytes())
    tensors = load_file(str(ckpt / "model.safetensors"))
    hidden, prefix = int(spec["hidden_size"]), "model.language_model.layers."
    for i in range(int(spec["num_hidden_layers"]) - n, int(spec["num_hidden_layers"])):
        full = spec["layer_types"][i] == "full_attention"
        hd = int(spec["global_head_dim"] if full else spec["head_dim"])
        kv = int(spec["num_key_value_heads"]) * hd
        for name, shape in (("k_proj", (kv, hidden)), ("v_proj", (kv, hidden)), ("k_norm", (hd,))):
            tensors[f"{prefix}{i}.self_attn.{name}.weight"] = np.full(shape, 7.0, np.float32)
    import torch

    tensors = {k: torch.as_tensor(v).to(torch.bfloat16) for k, v in tensors.items()}
    save_file(tensors, str(copy / "model.safetensors"))
    index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
    (copy / "model.safetensors.index.json").write_text(json.dumps(index))

    def make():
        # The fixture's options (NKI joint attention from NKI_MIN, vision), so that both backends
        # take the same attention path: only the KV-shared layers' unused weights differ.
        b = NeuronBackend(
            str(copy),
            tp=1,
            max_length=2048,
            opts={
                "env": {"NEURON_RT_VISIBLE_CORES": str(FIRST_CORE)},
                "dtype": "bfloat16",
                "applies_readout": False,
                "nki_joint": True,
                "nki_joint_min": NKI_MIN,
                "vision": True,
            },
        )
        return b, b.close

    got = devices.get(("kv-copy", str(copy)), make).forward(state, questions)
    np.testing.assert_array_equal(got, want)


def test_one_graph_per_layer_agrees_with_the_groups(layout, ckpt, cpu, neuron):
    """The default graphs (all non-shared layers in one, all shared ones on the rows in another)
    against one graph per layer: the same rows within the bf16 bound, both near the CPU's float32."""
    _kv_shared(layout)
    state, questions = _prompt(ckpt)
    truth = cpu["float32"].forward(state, questions)
    bound = _bf16_bound(cpu, state, questions)
    grouped = neuron().forward(state, questions)
    single = neuron(layers_per_graph=1, shared_per_graph=1).forward(state, questions)
    assert _rel(truth, grouped) < bound, ("grouped", _rel(truth, grouped), bound)
    assert _rel(truth, single) < bound, ("per layer", _rel(truth, single), bound)
    assert _rel(grouped, single) < bound, (_rel(grouped, single), bound)


# h ------------------------------------------------------------------------------------------


class TestRealCheckpoint:
    pytestmark = needs_real_neuron

    def test_its_first_golden_lines_conform(self, devices):
        """The first 20 text lines of the checkpoint's golden_vectors.jsonl against the conformance
        bounds (tests/core_conformance.py); a smoke test, not the 1,000-question check. Runs on
        STRANDS_NEURON_TP cores (load_backend's default for the checkpoint) from
        STRANDS_NEURON_CORES, or from core 0 when that is unset: the ranks would otherwise inherit
        the single core conftest.py pins the pytest process to."""
        from core_conformance import MEAN_ABS_DP, TOP1, agreement, read_golden_vectors

        from strands_decider.backends.neuron import default_tp
        from strands_decider.backends.neuron import load_backend as load_neuron
        from strands_decider.modeling import checkpoint_dir

        devices.release()
        path = checkpoint_dir(REAL)
        golden = Path(path) / "golden_vectors.jsonl"
        reference = read_golden_vectors(golden)
        lines = []
        with open(golden, encoding="utf-8") as f:
            for number, raw in enumerate(f):
                if raw.strip() and not (line := json.loads(raw))["images"]:
                    lines.append((number, line))
                if len(lines) == 20:
                    break
        tokenizer, config = load_tokenizer(path), DecisionConfig.load(path)
        with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mp.setenv("STRANDS_NEURON_WARM", "none")
            if not os.environ.get("STRANDS_NEURON_CORES"):
                tp = int(os.environ.get("STRANDS_NEURON_TP") or 0) or default_tp(path)
                mp.setenv("STRANDS_NEURON_CORES", f"0-{tp - 1}")
            backend = load_neuron(path)
        try:
            ours, ref = {}, {}
            for number, line in lines:
                rendered = render(Request.model_validate(line["request"]), tokenizer)
                names = list(line["questions"])
                rows = backend.forward(
                    line["state_ids"], [line["questions"][q]["question_ids"] for q in names]
                )
                probs = question_probabilities(rows, config, rendered)
                for name in names:
                    ours[(number, name)] = probs[name].tolist()
                    ref[(number, name)] = reference[(number, name)]
        finally:
            backend.close()
        a = agreement(ours, ref)
        assert a.top1 >= TOP1 and a.mean_abs_dp <= MEAN_ABS_DP, a
