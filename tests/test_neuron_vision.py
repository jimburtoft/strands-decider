"""The Neuron backend's vision path on the host, in float32, against the transformers backend:
tiny random checkpoints (tests/decision_support.py) of each design -- the 26B-A4B's and 31B's
tower (bidirectional image blocks), E2B's and E4B's (clipped linears, per-layer inputs, KV-shared
layers) and the 12B's encoder-free embedder -- one rank (neuron_model.Rank on the CPU), joint and
split packing, one and two images in the state; and a tower split over ranks it doesn't divide.
No NeuronCore."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from decision_support import (  # noqa: E402
    GEMMA4,
    GEMMA4_VISION,
    UNIFIED,
    image_b64,
    model_checkpoint,
    request,
)

from strands_decider.core import Request, load_tokenizer, render  # noqa: E402


def _index(path) -> None:
    """The Neuron backend reads a sharded checkpoint's index; save_pretrained wrote one file."""
    import json

    from safetensors import safe_open

    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        names = list(f.keys())
    index = {"weight_map": dict.fromkeys(names, "model.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))


def _neuron_rows(path, rendered, joint: bool) -> np.ndarray:
    from strands_decider.backends.neuron import NeuronBackend, pack, pack_joint
    from strands_decider.backends.neuron_model import Rank

    state = list(rendered.state_ids)
    questions = [list(q.question_ids) for q in rendered.questions.values()]
    rank = Rank(
        str(path),
        1,
        0,
        {
            "device": "cpu",
            "dtype": "float32",
            "compile": False,
            "max_positions": 4096,
            "vision": True,
        },
    )
    assert rank.vision is not None
    if joint:
        b = pack_joint(state, questions, pad_id=0)
    else:
        b = pack(
            state, questions, pad_id=0, state_buckets=(len(state) + 7,), question_buckets=(512,)
        )
    from strands_decider.backends.neuron import _image_processor

    shim = type("S", (), {"image_processor": _image_processor(str(path))})()
    pixels = NeuronBackend._image_inputs(shim, rendered.images)  # type: ignore[arg-type]
    b["images"] = NeuronBackend._image_batch(pixels, rendered.images, len(b["ids"]))
    with torch.no_grad():
        rows, _ = rank.forward(b)
    return rows[: len(questions)]


# E2B's and E4B's tower: clipped linears, 12 heads (here 6, which don't divide 4 ranks).
CLIPPED = {
    "use_clipped_linears": True,
    "num_attention_heads": 6,
    "num_key_value_heads": 6,
    "intermediate_size": 96,
}


def _clip(path, bound: float = 0.5) -> None:
    """Finite clip bounds that bind (a fresh checkpoint has +-inf): every linear's input in
    [-bound, bound], its output in [-bound / 2, bound / 2]."""
    from safetensors.torch import load_file, save_file

    w = load_file(str(path / "model.safetensors"))
    vals = {
        "input_min": -bound,
        "input_max": bound,
        "output_min": -bound / 2,
        "output_max": bound / 2,
    }
    for k in list(w):
        end = k.rsplit(".", 1)[1]
        if end in vals:
            w[k] = torch.tensor(vals[end], dtype=w[k].dtype)
    save_file(w, str(path / "model.safetensors"), metadata={"format": "pt"})


# The 26B-A4B's tower at 32 and 64 ranks splits its MLP columns over groups too (16 heads and
# 4,304 columns: 16 groups each). Here 6 heads and 72 columns, which over 16 ranks split into 2
# head groups and 8 MLP groups: the MLP groups (and differs from the heads' count).
GROUPED_MLP_TOWER = "grouped-mlp"
GROUPED_MLP = {**CLIPPED, "intermediate_size": 72}


def _ckpt(tmp_path, kind: str):
    """The 26B-A4B's / 31B's tower (GEMMA4_VISION), E2B's (GEMMA4: clipped, per-layer inputs,
    KV-shared layers), the 12B's encoder-free embedder (UNIFIED), or GROUPED_MLP_TOWER: the
    26B-A4B's decoder with a clipped tower of 6 heads and 72 MLP columns."""
    if kind == GROUPED_MLP_TOWER:
        path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION, vision=GROUPED_MLP)
    else:
        path = model_checkpoint(tmp_path / "ckpt", kind, vision=CLIPPED if kind == GEMMA4 else None)
    if kind in (GEMMA4, GROUPED_MLP_TOWER):
        _clip(path)
    _index(path)
    return path


@pytest.mark.parametrize("kind", [GEMMA4_VISION, GEMMA4, UNIFIED])
@pytest.mark.parametrize("n_images", [1, 2])
@pytest.mark.parametrize("joint", [True, False])
def test_image_rows_match_the_transformers_backend(
    tmp_path, kind: str, n_images: int, joint: bool
) -> None:
    from strands_decider.backends.transformers import load_backend

    path = _ckpt(tmp_path, kind)
    imgs = [image_b64(64, 48, seed=1), image_b64(40, 72, seed=2)][:n_images]
    rendered = render(Request.model_validate(request(imgs)), load_tokenizer(path))
    assert rendered.images
    ref = load_backend(str(path), dtype="float32", reuse_state=False).forward(
        list(rendered.state_ids),
        [list(q.question_ids) for q in rendered.questions.values()],
        rendered.images,
    )
    got = _neuron_rows(path, rendered, joint)
    np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3)


def test_vision_layer_ranks_sum_to_one_rank(tmp_path) -> None:
    """Two ranks, each with half the vision heads and half the MLP columns, whose row-parallel
    outputs are summed (the all-reduce), give one rank's encoder layer."""
    import transformers

    from strands_decider.backends import neuron_vision as nv
    from strands_decider.backends.neuron_model import Shards

    path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION)
    _index(path)
    vc = transformers.AutoConfig.from_pretrained(str(path)).vision_config
    sh = Shards(str(path))
    one = nv.load_vision(sh.get_full, vc, torch.float32, "cpu")
    two = [nv.load_vision(sh.get_full, vc, torch.float32, "cpu", 2, r) for r in (0, 1)]
    t = 18
    g = torch.Generator().manual_seed(4)
    h = torch.randn(t, vc.hidden_size, generator=g)
    pos = torch.stack(torch.meshgrid(torch.arange(6), torch.arange(3), indexing="xy"), -1)
    tb = nv.VisionTables(vc, torch.float32)(pos.reshape(-1, 2), 2)
    args = (tb["cos"], tb["sin"], tb["bias"])

    def layer(w, heads, reduce=None):
        return nv.vision_layer(
            h,
            *args,
            *[w["layers"][0][k] for k in nv.LAYER_NAMES],
            heads=heads,
            eps=1e-6,
            reduce=reduce,
        )

    want = layer(one, vc.num_attention_heads)
    heads = vc.num_attention_heads // 2
    # The two ranks in lockstep: each all-reduce returns the sum of both ranks' partials.
    import threading

    barrier = threading.Barrier(2)
    slots: list = [None, None]

    def reduce_for(r):
        def reduce(x):
            slots[r] = x
            barrier.wait()
            s = slots[0] + slots[1]
            barrier.wait()
            return s

        return reduce

    out: list = [None, None]

    def run(r):
        out[r] = layer(two[r], heads, reduce_for(r))

    th = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
    [x.start() for x in th]
    [x.join() for x in th]
    np.testing.assert_allclose(out[0].numpy(), want.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out[1].numpy(), want.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("kind", "world"),
    [(GEMMA4, 2), (GEMMA4, 4), (GEMMA4, 8), (GROUPED_MLP_TOWER, 16)],
)
def test_a_tower_that_does_not_divide_splits_over_groups(tmp_path, kind: str, world: int) -> None:
    """E2B's 12 heads over 8 ranks: here 6 heads and 96 MLP columns over 4 or 8 ranks, which
    split over gcd(6, ranks) = 2 groups of ranks (2 heads: 6 groups); the MLP columns divide.
    With 72 columns over 16 ranks the MLP groups too (gcd 8), as the 26B-A4B's does at 32 and
    64 ranks. Each rank's row-parallel outputs, summed over all the ranks (the all-reduce) and
    clamped after the sum, give one rank's whole layer, clipped linears included."""
    import threading

    import transformers

    from strands_decider.backends import neuron_vision as nv
    from strands_decider.backends.neuron_model import Shards

    path = _ckpt(tmp_path, kind)
    vc = transformers.AutoConfig.from_pretrained(str(path)).vision_config
    sh = Shards(str(path))
    one = nv.load_vision(sh.get_full, vc, torch.float32, "cpu")
    ranks = [nv.load_vision(sh.get_full, vc, torch.float32, "cpu", world, r) for r in range(world)]
    assert ranks[0]["heads"] == vc.num_attention_heads // nv.split_groups(6, world)
    gm = nv.split_groups(vc.intermediate_size, world)
    if kind == GROUPED_MLP_TOWER:
        assert 1 < gm < world  # the MLP columns group (8 groups of 2 ranks)
    t = 18
    h = torch.randn(t, vc.hidden_size, generator=torch.Generator().manual_seed(4)) * 3
    pos = torch.stack(torch.meshgrid(torch.arange(6), torch.arange(3), indexing="xy"), -1)
    tb = nv.VisionTables(vc, torch.float32)(pos.reshape(-1, 2), 2)

    def layer(w, reduce=None):
        lw = w["layers"][0]
        return nv.vision_layer(
            h,
            tb["cos"],
            tb["sin"],
            tb["bias"],
            *[lw[k] for k in nv.LAYER_NAMES],
            *[lw[k] for k in nv.CLIP_NAMES],
            heads=w["heads"],
            eps=1e-6,
            reduce=reduce,
        )

    want = layer(one)
    barrier = threading.Barrier(world)
    slots: list = [None] * world

    def reduce_for(r):
        def reduce(x):
            slots[r] = x
            barrier.wait()
            s = sum(slots[1:], slots[0])
            barrier.wait()
            return s

        return reduce

    out: list = [None] * world

    def run(r):
        out[r] = layer(ranks[r], reduce_for(r))

    th = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    [x.start() for x in th]
    [x.join() for x in th]
    for r in range(world):
        np.testing.assert_allclose(out[r].numpy(), want.numpy(), rtol=1e-4, atol=1e-4)


def _vision_ckpt(tmp_path, **decision):
    path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION, decision=decision or None)
    _index(path)
    return path


def test_vision_problem_allows_the_tiny_tower(tmp_path) -> None:
    """The tiny tower loads. The ranks don't enter into it: a tower whose heads or MLP columns
    don't divide them (the 26B-A4B's 16 heads and 4,304 columns at TP 32 or 64, E2B's 12 heads at
    TP 8) splits over fewer groups of ranks (load_vision,
    test_a_tower_that_does_not_divide_splits_over_groups)."""
    from strands_decider.backends.neuron_vision import vision_problem

    assert vision_problem(str(_vision_ckpt(tmp_path))) is None


def test_vision_problem_checks_inputs_and_weights(tmp_path) -> None:
    import json

    from strands_decider.backends.neuron_vision import TOWER_WEIGHT, UNIFIED_WEIGHT, vision_problem

    text_only = _vision_ckpt(tmp_path / "a", inputs=["text"])
    assert "takes no images" in vision_problem(str(text_only))

    no_weights = _vision_ckpt(tmp_path / "b")
    index = json.loads((no_weights / "model.safetensors.index.json").read_text())
    index["weight_map"] = {k: v for k, v in index["weight_map"].items() if "vision_tower" not in k}
    (no_weights / "model.safetensors.index.json").write_text(json.dumps(index))
    assert TOWER_WEIGHT not in index["weight_map"]
    assert "no vision tower" in vision_problem(str(no_weights))

    # Clipped linears (E2B, E4B) and the 12B's embedder run; a one-file checkpoint is read too.
    # Without their clip bounds a clipped tower is refused here rather than failing at rank load.
    clipped = _ckpt(tmp_path / "c", GEMMA4)
    assert vision_problem(str(clipped)) is None
    index = json.loads((clipped / "model.safetensors.index.json").read_text())
    index["weight_map"] = {
        k: v for k, v in index["weight_map"].items() if not k.endswith(("_min", "_max"))
    }
    (clipped / "model.safetensors.index.json").write_text(json.dumps(index))
    assert "no clip bounds" in vision_problem(str(clipped))
    unified = model_checkpoint(tmp_path / "d" / "ckpt", UNIFIED)
    assert not (unified / "model.safetensors.index.json").exists()
    assert vision_problem(str(unified)) is None
    from safetensors.torch import load_file, save_file

    w = load_file(str(unified / "model.safetensors"))
    del w[UNIFIED_WEIGHT]
    save_file(w, str(unified / "model.safetensors"), metadata={"format": "pt"})
    assert "no vision tower" in vision_problem(str(unified))


@pytest.mark.parametrize(
    ("tp", "opts", "takes", "health"),
    [
        (1, {"vision": True}, True, "on"),
        (4, {"vision": True}, True, "on"),  # 2 heads over 4 ranks: 2 groups of 2 ranks
        (1, {"vision": False}, False, "STRANDS_NEURON_VISION=0"),
        # The tiny checkpoint's base model is not among the measured ones: off, and /health
        # says so rather than naming a variable nobody set.
        (1, {}, False, "not measured"),
    ],
)
def test_the_backend_falls_back_to_no_vision(
    tmp_path, monkeypatch, tp, opts, takes, health
) -> None:
    """NeuronBackend decides once, on the host, whether its ranks load the tower; when they
    can't, it starts without it (images get 422 NO_VISION) and warns why. The ranks are stubbed:
    no worker process starts."""
    import warnings

    from strands_decider.backends import neuron
    from strands_decider.core import NO_VISION

    seen: dict = {}

    class _Proc:
        def __init__(self, target, args, daemon):
            seen["vision"] = args[4]["vision"]

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    monkeypatch.setattr(ctx, "Process", _Proc)
    monkeypatch.setattr(neuron.NeuronBackend, "_get", lambda self, timeout: ("ready",))
    path = _vision_ckpt(tmp_path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        b = neuron.NeuronBackend(str(path), tp=tp, compile=False, opts=dict(opts))
    try:
        assert b.takes_images is takes and seen["vision"] is takes
        assert (b.image_problem is None) if takes else (b.image_problem == NO_VISION)
        if not takes and opts.get("vision"):
            assert any("images are refused" in str(x.message) for x in w)
        assert health in b.describe()["vision"]
    finally:
        b.close()


def _stub_ranks(monkeypatch) -> None:
    """NeuronBackend with no worker processes (load succeeds at once)."""
    import multiprocessing

    from strands_decider.backends import neuron

    class _Proc:
        def __init__(self, target, args, daemon):
            pass

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    ctx = multiprocessing.get_context("spawn")
    monkeypatch.setattr(ctx, "Process", _Proc)
    monkeypatch.setattr(neuron.NeuronBackend, "_get", lambda self, timeout: ("ready",))


def test_a_processor_that_fails_to_load_is_warned(tmp_path, monkeypatch) -> None:
    """Images on, but the image processor doesn't load: the server starts without images
    (NO_VISION) and warns why, as for the other fallbacks."""
    import warnings

    import transformers

    from strands_decider.backends import neuron

    _stub_ranks(monkeypatch)

    def broken(*a, **k):
        raise OSError("no processor here")

    monkeypatch.setattr(transformers.Gemma4ImageProcessorPil, "from_pretrained", broken)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        b = neuron.NeuronBackend(
            str(_vision_ckpt(tmp_path)), tp=1, compile=False, opts={"vision": True}
        )
    try:
        assert not b.takes_images
        assert "image processor" in b.describe()["vision"]
        assert any("images are refused" in str(x.message) for x in w)
    finally:
        b.close()


def test_the_engine_refuses_images_without_the_tower_on_the_cpu(tmp_path, monkeypatch) -> None:
    """load_decision_engine(device="neuron") with STRANDS_NEURON_VISION=0 and stubbed ranks: an
    image request is refused (RequestRefused, the server's 422) with NO_VISION before it reaches
    the device, and /health's backend reports why (the device test's contract, under CI)."""
    from decision_support import request as make_request

    from strands_decider.core import NO_VISION
    from strands_decider.decision import load_decision_engine
    from strands_decider.refusals import RequestRefused

    _stub_ranks(monkeypatch)
    monkeypatch.setenv("STRANDS_NEURON_TP", "1")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    monkeypatch.setenv("STRANDS_NEURON_EAGER", "1")
    monkeypatch.setenv("STRANDS_NEURON_VISION", "0")
    engine = load_decision_engine(str(_vision_ckpt(tmp_path)), device="neuron")
    try:
        assert engine.image_problem == NO_VISION
        with pytest.raises(RequestRefused, match=NO_VISION):
            engine.evaluate(Request.model_validate(make_request([image_b64(64, 48)])))
        assert "STRANDS_NEURON_VISION=0" in engine.backend.describe()["vision"]
    finally:
        engine.backend.close()


def test_a_multi_pass_image_request_encodes_its_images_once(tmp_path, monkeypatch) -> None:
    """A request whose questions take several passes: the first pass carries the pixels, the
    others none (the rank reuses the first pass's soft tokens), and every pass's rows equal those
    of the request in one pass. The backend's passes run on one CPU rank (neuron_model.Rank)."""
    from strands_decider.backends import neuron
    from strands_decider.backends.neuron_model import Rank

    _stub_ranks(monkeypatch)
    path = _vision_ckpt(tmp_path)
    b = neuron.NeuronBackend(
        str(path), tp=1, compile=False, opts={"vision": True, "applies_readout": False}
    )
    rank = Rank(
        str(path),
        1,
        0,
        {
            "device": "cpu",
            "dtype": "float32",
            "compile": False,
            "max_positions": 8192,
            "vision": True,
        },
    )
    sent: list = []

    def run(batch):
        sent.append(batch.get("images"))
        b._req += 1
        with torch.no_grad():
            rows, t = rank.forward(batch)
        return rows, t

    b._run = run
    try:
        rendered = render(
            Request.model_validate(request([image_b64(64, 48)])), load_tokenizer(path)
        )
        state = list(rendered.state_ids)
        questions = [list(q.question_ids) for q in rendered.questions.values()]
        one = b.forward(state, questions, rendered.images)
        assert len(sent) == 1 and sent[0]["pixels"] is not None
        sent.clear()
        b.row_buckets = (1,)  # one question per pass
        many = b.forward(state, questions, rendered.images)
        assert len(sent) == len(questions) > 1
        assert sent[0]["pixels"] is not None
        assert all(s["pixels"] is None and s["key"] == sent[0]["key"] for s in sent[1:])
        assert [s["last"] for s in sent] == [False] * (len(sent) - 1) + [True]
        np.testing.assert_allclose(many, one, rtol=1e-5, atol=1e-5)
    finally:
        b.close()


def test_a_rank_holds_no_soft_tokens_after_an_image_request(tmp_path, monkeypatch) -> None:
    """The rank keeps a request's soft tokens between its passes and drops them after its last
    one: after a one-pass and a multi-pass image request it holds none, and a later pass that
    tries to reuse them raises. A request whose second pass fails leaves none either. One CPU
    rank (neuron_model.Rank) behind the backend, as above."""
    from strands_decider.backends import neuron
    from strands_decider.backends.neuron_model import Rank

    _stub_ranks(monkeypatch)
    path = _vision_ckpt(tmp_path)
    b = neuron.NeuronBackend(
        str(path), tp=1, compile=False, opts={"vision": True, "applies_readout": False}
    )
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 8192}
    rank = Rank(str(path), 1, 0, {**opts, "vision": True})
    held: list = []
    fail_at: list = []

    def run(batch):
        b._req += 1
        if fail_at and len(held) == fail_at[0]:
            # a failing pass: the rank raises inside its forward (after the first pass encoded)
            batch = {**batch, "ids": None}
        try:
            with torch.no_grad():
                return rank.forward(batch)
        finally:
            held.append(rank._soft is not None)

    b._run = run
    try:
        rendered = render(
            Request.model_validate(request([image_b64(64, 48)])), load_tokenizer(path)
        )
        state = list(rendered.state_ids)
        questions = [list(q.question_ids) for q in rendered.questions.values()]
        b.forward(state, questions, rendered.images)
        assert held == [False] and rank._soft is None and rank._soft_key is None
        held.clear()
        b.row_buckets = (1,)  # one question per pass
        b.forward(state, questions, rendered.images)
        assert held == [True] * (len(questions) - 1) + [False]
        assert rank._soft is None and rank._soft_key is None
        # The request's key is gone: a pass that reuses it raises.
        stale = b._pack(state, questions[:1])
        imgs = b._image_batch(b._image_inputs(rendered.images), rendered.images, len(stale["ids"]))
        stale["images"] = {**imgs, "pixels": None, "positions": None, "key": b._req, "last": True}
        with pytest.raises(ValueError, match="no soft tokens"):
            rank.forward(stale)
        held.clear()
        fail_at.append(1)
        with pytest.raises(Exception):  # noqa: B017
            b.forward(state, questions, rendered.images)
        assert held == [True, False] and rank._soft is None
    finally:
        b.close()


def test_patches_from_a_caller_equal_the_processors(tmp_path) -> None:
    """forward_patches' inputs (a caller's (rows, cols, HWC patches), as Infinity sends them),
    padded and positioned on the host, equal what Gemma 4's image processor gives _image_inputs."""
    import transformers

    from strands_decider.backends.neuron import NeuronBackend, _PatchTower

    path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION)
    rendered = render(
        Request.model_validate(request([image_b64(64, 48, seed=1)])), load_tokenizer(path)
    )
    proc = transformers.Gemma4ImageProcessorPil.from_pretrained(str(path))
    shim = type("S", (), {"image_processor": proc})()
    want = NeuronBackend._image_inputs(shim, rendered.images)  # type: ignore[arg-type]
    pos = want["positions"][0]
    n = int((pos[:, 0] >= 0).sum())
    rows, cols = int(pos[:n, 1].max()) + 1, int(pos[:n, 0].max()) + 1
    seen: dict = {}

    class _Probe(NeuronBackend):
        def __init__(self):
            self.image_processor = proc
            self.patch_tower = _PatchTower.of(str(path))

        def _forward_alone(self, state, questions, images=(), deadline=None, pixels=None):
            seen.update(pixels=pixels, images=images)
            return np.zeros((1, 1))

    im = rendered.images[0]
    state = list(rendered.state_ids)
    _Probe().forward_patches(state, [[2]], [(im.start, rows, cols, want["pixels"][0][:n])])
    np.testing.assert_array_equal(seen["pixels"]["positions"][0], pos)
    np.testing.assert_array_equal(seen["pixels"]["pixels"][0], want["pixels"][0])
    assert (seen["images"][0].start, seen["images"][0].tokens) == (im.start, im.tokens)


def _patchify(img: np.ndarray, p: int = 16) -> np.ndarray:
    """The documented forward_patches layout, in NumPy alone: [H, W, 3] uint8 -> [rows * cols,
    p * p * 3] float32 in [0, 1], patches row by row, each patch's pixels row by row and their
    channels last (HWC)."""
    h, w, _ = img.shape
    rows, cols = h // p, w // p
    x = img.astype(np.float32) / 255.0
    return x.reshape(rows, p, cols, p, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, p * p * 3)


def _resized(rendered_image) -> np.ndarray:
    from strands_decider.backends.images import image_pixels

    return np.asarray(image_pixels(rendered_image).convert("RGB"))


def test_numpy_patches_in_the_documented_layout_equal_the_processors(tmp_path) -> None:
    """Patches built in NumPy from the resized image, in forward_patches' documented layout (row
    by row, HWC, rescaled to [0, 1]), give exactly the tower inputs Gemma 4's image processor
    gives for the same image: the docstring's layout is the processor's."""
    import transformers

    from strands_decider.backends.neuron import NeuronBackend, _PatchTower

    path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION)
    rendered = render(
        Request.model_validate(request([image_b64(96, 48, seed=3)])), load_tokenizer(path)
    )
    proc = transformers.Gemma4ImageProcessorPil.from_pretrained(str(path))
    shim = type("S", (), {"image_processor": proc})()
    want = NeuronBackend._image_inputs(shim, rendered.images)  # type: ignore[arg-type]
    img = _resized(rendered.images[0])
    patches = _patchify(img)
    rows, cols = img.shape[0] // 16, img.shape[1] // 16
    seen: dict = {}

    class _Probe(NeuronBackend):
        def __init__(self):
            self.image_processor = proc
            self.patch_tower = _PatchTower.of(str(path))

        def _forward_alone(self, state, questions, images=(), deadline=None, pixels=None):
            seen.update(pixels=pixels)
            return np.zeros((1, 1))

    im = rendered.images[0]
    state = list(rendered.state_ids)
    _Probe().forward_patches(state, [[2]], [(im.start, rows, cols, patches)])
    np.testing.assert_array_equal(seen["pixels"]["positions"][0], want["positions"][0])
    np.testing.assert_allclose(seen["pixels"]["pixels"][0], want["pixels"][0], rtol=0, atol=1e-6)


def _patch_probe(tmp_path):
    """A NeuronBackend whose device is a stub that records whether a call got that far, with the
    tiny tower's geometry, and a state with two images' placeholders."""
    import transformers

    from strands_decider.backends.neuron import NeuronBackend, _PatchTower

    path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION)
    rendered = render(
        Request.model_validate(request([image_b64(64, 48, seed=1), image_b64(48, 96, seed=2)])),
        load_tokenizer(path),
    )
    proc = transformers.Gemma4ImageProcessorPil.from_pretrained(str(path))
    reached: list = []

    class _Probe(NeuronBackend):
        def __init__(self):
            self.image_processor = proc
            self.patch_tower = _PatchTower.of(str(path))

        def _forward_alone(self, state, questions, images=(), deadline=None, pixels=None):
            reached.append(images)
            return np.zeros((1, 1))

    good = []
    for im in rendered.images:
        img = _resized(im)
        good.append((im.start, img.shape[0] // 16, img.shape[1] // 16, _patchify(img)))
    return _Probe(), list(rendered.state_ids), good, reached


def _bad(good, state):
    """(case, images, state, message) the host must refuse; good[0] is image 0's 4-tuple."""
    s0, r0, c0, p0 = good[0]
    s1, r1, c1, p1 = good[1]
    text = next(i for i, t in enumerate(state) if t not in (258880,) and i + 1 < s0)
    nan = p0.copy()
    nan[0, 0] = np.nan
    return [
        ("rows 0", [(s0, 0, c0, p0[:0])], state, "positive multiples"),
        ("cols -3", [(s0, r0, -3, p0)], state, "positive multiples"),
        (
            "rows not a multiple of k",
            [(s0, r0 - 1, c0, p0[: (r0 - 1) * c0])],
            state,
            "multiples of 3",
        ),
        ("start -4", [(-4, r0, c0, p0)], state, "outside the state"),
        ("past the state", [(len(state) - 2, r0, c0, p0)], state, "outside the state"),
        ("on text", [(text, r0, c0, p0)], state, "image placeholder tokens"),
        (
            "into image 1",
            [(s0, r0, c0, p0), (s0 + 1, r0, c0, p0)],
            state,
            "image placeholder|overlap",
        ),
        ("same start twice", [(s0, r0, c0, p0), (s0, r0, c0, p0)], state, "overlap"),
        (
            "too many patches",
            [(s0, 300, 30, np.zeros((9000, 768), np.float32))],
            state,
            "more than",
        ),
        ("100 wide", [(s0, r0, c0, p0[:, :100])], state, r"must be \[\d+, 768\]"),
        ("fewer rows", [(s0, r0, c0, p0[:-1])], state, r"must be \[\d+, 768\]"),
        ("NaN", [(s0, r0, c0, nan)], state, "finite"),
        ("0 to 255", [(s0, r0, c0, p0 * 255)], state, r"in \[0, 1\]"),
        ("negative", [(s0, r0, c0, p0 - 0.5)], state, r"in \[0, 1\]"),
        ("uint8", [(s0, r0, c0, (p0 * 255).astype(np.uint8))], state, "floats"),
        ("float start", [(float(s0), r0, c0, p0)], state, "integer start"),
        ("three fields", [(s0, r0, c0)], state, "expected"),
        (
            "text where image 1 was",
            [(s0, r0, c0, p0), (s1, r1, c1, p1)],
            [t if not s1 <= i < s1 + 3 else 10 for i, t in enumerate(state)],
            "image placeholder",
        ),
        # Placeholders that no image covers: the state's count must equal the images' soft tokens.
        ("only image 0", [(s0, r0, c0, p0)], state, "cover"),
        ("only image 1", [(s1, r1, c1, p1)], state, "cover"),
        ("no images", [], state, "no images cover"),
        (
            "image 0 smaller than its placeholders",
            [(s0, r0 - 3, c0, p0[: (r0 - 3) * c0]), (s1, r1, c1, p1)],
            state,
            "cover",
        ),
    ]


@pytest.mark.parametrize("case", range(22))
def test_forward_patches_refuses_what_doesnt_fit_the_state_or_the_tower(tmp_path, case) -> None:
    """Each mismatch between a caller's images and the state or the tower raises ValueError on the
    host, before the call waits for the device; the documented call goes through."""
    b, state, good, reached = _patch_probe(tmp_path)
    cases = _bad(good, state)
    assert len(cases) == 22
    name, images, st, message = cases[case]
    with pytest.raises(ValueError, match=message):
        b.forward_patches(st, [[2]], images)
    assert not reached, name
    b.forward_patches(state, [[2]], good)
    assert [(im.start, im.tokens) for im in reached[0]] == [(s, r * c // 9) for s, r, c, _ in good]


def test_forward_patches_refuses_the_12b(tmp_path) -> None:
    """The 12B's embedder takes no patches: the flag read at load from its vision config
    (_PatchTower.takes_patches), not the processor's class name, refuses the call."""
    from strands_decider.backends.neuron import NeuronBackend, _PatchTower

    path = model_checkpoint(tmp_path / "ckpt", UNIFIED)
    tower = _PatchTower.of(str(path))
    assert not tower.takes_patches

    class _Probe(NeuronBackend):
        def __init__(self):
            self.image_processor = object()
            self.patch_tower = tower

    with pytest.raises(ValueError, match="Gemma 4's vision tower's patches only"):
        _Probe().forward_patches([1], [[2]], [(0, 3, 3, np.zeros((9, 768), np.float32))])


def test_forward_patches_reads_the_tower_geometry_from_the_vision_config(tmp_path) -> None:
    """k, the patch side and the most soft tokens come from the checkpoint's vision config: a
    tower with a 2 x 2 pooling kernel and 70 soft tokens takes 280 patches of 2 x 2 per soft
    token, and refuses 3 x 3 grids."""
    import json

    from strands_decider.backends.neuron import _PatchTower

    path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION)
    cfg = json.loads((path / "config.json").read_text())
    cfg["vision_config"] |= {"pooling_kernel_size": 2, "default_output_length": 70}
    (path / "config.json").write_text(json.dumps(cfg))
    t = _PatchTower.of(str(path))
    assert (t.p, t.k, t.max_soft, t.max_patches, t.takes_patches) == (16, 2, 70, 280, True)


def test_forward_patches_matches_forward_over_several_passes(tmp_path, monkeypatch) -> None:
    """On one CPU rank (neuron_model.Rank) behind the backend: forward_patches with NumPy-built
    patches gives the rows forward gives for the same images, in one pass and when each question
    takes its own pass (the first carrying the pixels, the rest reusing the rank's soft tokens),
    and the rank holds no soft tokens after either."""
    from strands_decider.backends import neuron
    from strands_decider.backends.neuron_model import Rank

    _stub_ranks(monkeypatch)
    path = _vision_ckpt(tmp_path)
    b = neuron.NeuronBackend(
        str(path), tp=1, compile=False, opts={"vision": True, "applies_readout": False}
    )
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 8192}
    rank = Rank(str(path), 1, 0, {**opts, "vision": True})
    sent: list = []

    def run(batch):
        sent.append(batch.get("images"))
        b._req += 1
        with torch.no_grad():
            return rank.forward(batch)

    b._run = run
    try:
        rendered = render(
            Request.model_validate(request([image_b64(64, 48, seed=1), image_b64(48, 96, seed=2)])),
            load_tokenizer(path),
        )
        state = list(rendered.state_ids)
        questions = [list(q.question_ids) for q in rendered.questions.values()]
        patched = []
        for im in rendered.images:
            img = _resized(im)
            patched.append((im.start, img.shape[0] // 16, img.shape[1] // 16, _patchify(img)))
        for buckets in ((128,), (1,)):  # one pass; one question per pass
            b.row_buckets = buckets
            sent.clear()
            want = b.forward(state, questions, rendered.images)
            n = len(sent)
            got = b.forward_patches(state, questions, patched)
            assert len(sent) == 2 * n and n == (1 if buckets == (128,) else len(questions))
            assert sent[n]["pixels"] is not None and all(s["pixels"] is None for s in sent[n + 1 :])
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
            assert rank._soft is None and rank._soft_key is None
    finally:
        b.close()
