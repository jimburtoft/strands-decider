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


def _ckpt(tmp_path, kind: str):
    """The 26B-A4B's / 31B's tower (GEMMA4_VISION), E2B's (GEMMA4: clipped, per-layer inputs,
    KV-shared layers), or the 12B's encoder-free embedder (UNIFIED)."""
    path = model_checkpoint(tmp_path / "ckpt", kind, vision=CLIPPED if kind == GEMMA4 else None)
    if kind == GEMMA4:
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


@pytest.mark.parametrize("world", [2, 4, 8])
def test_a_tower_that_does_not_divide_splits_over_groups(tmp_path, world: int) -> None:
    """E2B's 12 heads over 8 ranks: here 6 heads and 96 MLP columns over 4 or 8 ranks, which
    split over gcd(6, ranks) = 2 groups of ranks (2 heads: 6 groups). Each rank's row-parallel
    outputs, summed over all the ranks (the all-reduce) and clamped after the sum, give one
    rank's whole layer, clipped linears included."""
    import threading

    import transformers

    from strands_decider.backends import neuron_vision as nv
    from strands_decider.backends.neuron_model import Shards

    path = _ckpt(tmp_path, GEMMA4)
    vc = transformers.AutoConfig.from_pretrained(str(path)).vision_config
    sh = Shards(str(path))
    one = nv.load_vision(sh.get_full, vc, torch.float32, "cpu")
    ranks = [nv.load_vision(sh.get_full, vc, torch.float32, "cpu", world, r) for r in range(world)]
    assert ranks[0]["heads"] == vc.num_attention_heads // nv.split_groups(6, world)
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


def test_vision_problem_allows_a_tower_that_splits(tmp_path) -> None:
    """The tiny tower (2 heads, 64 MLP columns) splits over 1 and 2 ranks."""
    from strands_decider.backends.neuron_vision import vision_problem

    path = _vision_ckpt(tmp_path)
    assert vision_problem(str(path), 1) is None
    assert vision_problem(str(path), 2) is None


def test_vision_problem_allows_any_number_of_ranks(tmp_path) -> None:
    """A tower whose heads or MLP columns don't divide the ranks (the 26B-A4B's 16 heads and 4,304
    columns at TP 32 or 64; E2B's 12 heads at TP 8; here 2 heads at 4) splits over fewer groups
    of ranks (load_vision), so it is no reason to refuse images."""
    from strands_decider.backends.neuron_vision import vision_problem

    path = _vision_ckpt(tmp_path)
    for world in (3, 4, 64):
        assert vision_problem(str(path), world) is None


def test_vision_problem_checks_inputs_and_weights(tmp_path) -> None:
    import json

    from strands_decider.backends.neuron_vision import TOWER_WEIGHT, UNIFIED_WEIGHT, vision_problem

    text_only = _vision_ckpt(tmp_path / "a", inputs=["text"])
    assert "takes no images" in vision_problem(str(text_only), 1)

    no_weights = _vision_ckpt(tmp_path / "b")
    index = json.loads((no_weights / "model.safetensors.index.json").read_text())
    index["weight_map"] = {k: v for k, v in index["weight_map"].items() if "vision_tower" not in k}
    (no_weights / "model.safetensors.index.json").write_text(json.dumps(index))
    assert TOWER_WEIGHT not in index["weight_map"]
    assert "no vision tower" in vision_problem(str(no_weights), 1)

    # Clipped linears (E2B, E4B) and the 12B's embedder run; a one-file checkpoint is read too.
    assert vision_problem(str(_ckpt(tmp_path / "c", GEMMA4)), 8) is None
    unified = model_checkpoint(tmp_path / "d" / "ckpt", UNIFIED)
    assert not (unified / "model.safetensors.index.json").exists()
    assert vision_problem(str(unified), 16) is None
    from safetensors.torch import load_file, save_file

    w = load_file(str(unified / "model.safetensors"))
    del w[UNIFIED_WEIGHT]
    save_file(w, str(unified / "model.safetensors"), metadata={"format": "pt"})
    assert "no vision tower" in vision_problem(str(unified), 16)


@pytest.mark.parametrize(
    ("tp", "opts", "takes"),
    [
        (1, {"vision": True}, True),
        (4, {"vision": True}, True),  # 2 heads over 4 ranks: 2 groups of 2 ranks
        (1, {"vision": False}, False),
        (1, {}, False),  # the tiny checkpoint's base model is not among the measured ones
    ],
)
def test_the_backend_falls_back_to_no_vision(tmp_path, monkeypatch, tp, opts, takes) -> None:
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
    finally:
        b.close()
