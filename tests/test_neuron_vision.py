"""The Neuron backend's vision path on the host, in float32, against the transformers backend:
a tiny random Gemma 4 checkpoint with a vision tower (tests/decision_support.py, the 26B-A4B's and
31B's design: bidirectional image blocks), one rank (neuron_model.Rank on the CPU), joint and split
packing, one and two images in the state. No NeuronCore."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from decision_support import GEMMA4_VISION, image_b64, model_checkpoint, request  # noqa: E402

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
    import transformers

    proc = transformers.Gemma4ImageProcessorPil.from_pretrained(str(path))
    shim = type("S", (), {"image_processor": proc})()
    pixels = NeuronBackend._image_inputs(shim, rendered.images)  # type: ignore[arg-type]
    b["images"] = NeuronBackend._image_batch(pixels, rendered.images, len(b["ids"]))
    with torch.no_grad():
        rows, _ = rank.forward(b)
    return rows[: len(questions)]


@pytest.mark.parametrize("n_images", [1, 2])
@pytest.mark.parametrize("joint", [True, False])
def test_image_rows_match_the_transformers_backend(tmp_path, n_images: int, joint: bool) -> None:
    from strands_decider.backends.transformers import load_backend

    path = model_checkpoint(tmp_path / "ckpt", GEMMA4_VISION)
    _index(path)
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


def test_patches_from_a_caller_equal_the_processors(tmp_path) -> None:
    """forward_patches' inputs (a caller's (rows, cols, HWC patches), as Infinity sends them),
    padded and positioned on the host, equal what Gemma 4's image processor gives _image_inputs."""
    import transformers

    from strands_decider.backends.neuron import NeuronBackend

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
    seen = {}

    class _Probe(NeuronBackend):
        def __init__(self):
            self.image_processor = proc

        def forward(self, state, questions, images=(), pixels=None):
            seen.update(pixels=pixels, images=images)
            return np.zeros((1, 1))

    im = rendered.images[0]
    _Probe().forward_patches([1], [[2]], [(im.start, rows, cols, want["pixels"][0][:n])])
    np.testing.assert_array_equal(seen["pixels"]["positions"][0], pos)
    np.testing.assert_array_equal(seen["pixels"]["pixels"][0], want["pixels"][0])
    assert (seen["images"][0].start, seen["images"][0].tokens) == (im.start, im.tokens)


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
