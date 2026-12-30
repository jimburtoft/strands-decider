"""The Neuron decoder's mixture-of-experts layers (Gemma 4 26B-A4B's `enable_moe_block`) against
transformers' own Gemma 4 text model, on a tiny random checkpoint, on the host in float32:
neuron_model.Rank at world 1 (all experts on one rank), joint and split packing, each question's
final-norm row against the reference run of its own prompt under prefix_bidir. No NeuronCore."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")


def _tiny_checkpoint(path, moe: bool = True):
    from safetensors.torch import save_file
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    text = dict(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=48,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        attention_k_eq_v=True,
        enable_moe_block=moe,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=24,
        hidden_activation="gelu_pytorch_tanh",
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        sliding_window=8,
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1e6,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
        },
        final_logit_softcapping=30.0,
        rms_norm_eps=1e-6,
        pad_token_id=0,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(**text)
    model = Gemma4TextModel(cfg).float()
    with torch.no_grad():  # random norms, scales and routing, not the init's ones
        for name, p in model.named_parameters():
            if p.dim() == 1 or "scale" in name:
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.08)
        for layer in model.layers:
            layer.layer_scalar.fill_(0.9)
    sd = {"model.language_model." + k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(path / "model.safetensors"))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in sd}})
    )
    cfg.save_pretrained(str(path))
    return model


def _reference_rows(model, state, questions):
    from strands_decider.backends.transformers_attention import ATTENTION, StateSplit, _attention

    transformers.AttentionInterface.register(ATTENTION, _attention)
    model.config._attn_implementation = ATTENTION
    out = []
    for q in questions:
        ids = torch.tensor([state + q])
        mask = {t: StateSplit(len(state)) for t in set(model.config.layer_types)}
        h = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=torch.arange(ids.shape[1])[None],
            use_cache=False,
        ).last_hidden_state
        out.append(h[0, -1].float().numpy())
    return np.stack(out)


@pytest.mark.parametrize("moe", [True, False])
@pytest.mark.parametrize("joint", [True, False])
def test_decoder_matches_transformers(tmp_path, moe: bool, joint: bool) -> None:
    from strands_decider.backends.neuron import pack, pack_joint
    from strands_decider.backends.neuron_model import Rank

    model = _tiny_checkpoint(tmp_path, moe=moe)
    rng = np.random.default_rng(1)
    state = [int(x) for x in rng.integers(1, 512, 23)]
    questions = [[int(x) for x in rng.integers(1, 512, n)] for n in (5, 1, 9)]
    with torch.no_grad():
        rank = Rank(
            str(tmp_path),
            1,
            0,
            {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 1024},
        )
        assert bool(rank.top_k) == moe
        b = (
            pack_joint(state, questions, pad_id=0)
            if joint
            else pack(state, questions, pad_id=0, state_buckets=(32,), question_buckets=(16, 32))
        )
        rows, _ = rank.forward(b)
        ref = _reference_rows(model, state, questions)
    np.testing.assert_allclose(rows[: len(questions)], ref, rtol=2e-4, atol=2e-4)


def test_expert_parallel_ranks_sum_to_one_rank(tmp_path) -> None:
    """Two ranks, each with half the experts and half the dense MLP's columns, whose partial
    feed-forward outputs are summed (the reduce), give what one rank with everything gives."""
    from strands_decider.backends.neuron_model import MOE_NAMES, Rank, _ffn_moe

    _tiny_checkpoint(tmp_path, moe=True)
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 64}
    one = Rank(str(tmp_path), 1, 0, opts)
    ranks = [Rank(str(tmp_path), 2, r, opts) for r in (0, 1)]
    assert [r.layers[0]["e_ids"].tolist() for r in ranks] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    h = torch.randn(11, 64, generator=torch.Generator().manual_seed(2))

    def ffn(rank, i, reduce):
        w = rank.layers[i]
        return _ffn_moe(
            h,
            w["w_gu"],
            w["w_down"],
            w["ln_pre_ff"],
            w["ln_post_ff"],
            tuple(w[k] for k in MOE_NAMES),
            one.eps,
            reduce,
            None,
            one.top_k,
        )

    with torch.no_grad():
        for i in range(len(one.layers)):
            want = ffn(one, i, lambda x: x)
            other: list = []
            ffn(ranks[1], i, lambda x, o=other: o.append(x) or x)
            got = ffn(ranks[0], i, lambda x, o=other: x + o[0])
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-5, atol=1e-5)


def test_experts_placed_by_load_give_the_same_layer(tmp_path) -> None:
    """With an expert load, each layer's experts go to the ranks by it (not in ranges); the two
    ranks' partial outputs still sum to one rank's, and each rank holds its own experts' weights."""
    from strands_decider.backends.neuron_model import MOE_NAMES, Rank, _ffn_moe, expert_placement

    _tiny_checkpoint(tmp_path, moe=True)
    load = [[8, 1, 7, 2, 6, 3, 5, 4]] * 3 + [[1, 1, 1, 1, 1, 1, 9, 9]] * 3
    place = expert_placement(load, 6, 8, 2)
    assert place[0] == [[0, 1, 6, 7], [2, 3, 4, 5]]  # loads 8+1+5+4 and 7+2+6+3
    assert place[3] == [[0, 2, 4, 6], [1, 3, 5, 7]]  # the two hot experts on different ranks
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 64}
    one = Rank(str(tmp_path), 1, 0, opts)
    ranks = [Rank(str(tmp_path), 2, r, {**opts, "expert_load": load}) for r in (0, 1)]
    assert ranks[1].layers[3]["e_ids"].tolist() == [1, 3, 5, 7]
    torch.testing.assert_close(ranks[1].layers[3]["e_gu"], one.layers[3]["e_gu"][:, [1, 3, 5, 7]])
    torch.testing.assert_close(ranks[0].layers[0]["e_down"], one.layers[0]["e_down"][[0, 1, 6, 7]])
    h = torch.randn(11, 64, generator=torch.Generator().manual_seed(2))

    def ffn(rank, i, reduce):
        w = rank.layers[i]
        return _ffn_moe(
            h,
            w["w_gu"],
            w["w_down"],
            w["ln_pre_ff"],
            w["ln_post_ff"],
            tuple(w[k] for k in MOE_NAMES),
            one.eps,
            reduce,
            None,
            one.top_k,
        )

    with torch.no_grad():
        for i in range(len(one.layers)):
            want = ffn(one, i, lambda x: x)
            other: list = []
            ffn(ranks[1], i, lambda x, o=other: o.append(x) or x)
            got = ffn(ranks[0], i, lambda x, o=other: x + o[0])
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("world", [2, 4])
def test_split_experts_give_the_same_layer(tmp_path, world: int) -> None:
    """With extra slots per rank (expert_split), the busiest experts run in parts on several
    ranks, each part on its share of the tokens; the ranks' partial outputs still sum to one
    rank's."""
    from strands_decider.backends.neuron_model import MOE_NAMES, Rank, _ffn_moe, expert_slots

    _tiny_checkpoint(tmp_path, moe=True)
    load = [[30, 1, 1, 1, 1, 1, 1, 9]] * 6
    slots = expert_slots(load, 6, 8, world, 1)
    for lay in slots:
        assert {len(g) for g in lay} == {8 // world + 1}
        assert all(len({e for e, _, _ in g}) == len(g) for g in lay)  # no expert twice on a rank
        parts = {(e, j, n) for g in lay for e, j, n in g}
        assert {e for e, _, _ in parts} == set(range(8))
        assert all({j for x, j, _ in parts if x == e} == set(range(n)) for e, _, n in parts)
    assert max(n for g in slots[0] for e, _, n in g if e == 0) == world  # the hot one, split most
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 64}
    one = Rank(str(tmp_path), 1, 0, opts)
    split = {**opts, "expert_load": load, "expert_split": 1}
    ranks = [Rank(str(tmp_path), world, r, split) for r in range(world)]
    assert tuple(ranks[0].layers[0]["e_ids"].shape) == (3, 8 // world + 1)
    h = torch.randn(13, 64, generator=torch.Generator().manual_seed(4))

    def ffn(rank, i, reduce):
        w = rank.layers[i]
        return _ffn_moe(
            h,
            w["w_gu"],
            w["w_down"],
            w["ln_pre_ff"],
            w["ln_post_ff"],
            tuple(w[k] for k in MOE_NAMES),
            one.eps,
            reduce,
            None,
            one.top_k,
        )

    with torch.no_grad():
        for i in range(len(one.layers)):
            want = ffn(one, i, lambda x: x)
            others: list = []
            for r in ranks[1:]:
                ffn(r, i, lambda x, o=others: o.append(x) or x)
            got = ffn(ranks[0], i, lambda x, o=others: x + sum(o))
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-5, atol=1e-5)
    # Each rank's first 8 / world slots hold part 0 of distinct experts, every expert once.
    for lay in slots:
        prim = [g[: 8 // world] for g in lay]
        assert all(j == 0 for g in prim for _, j, _ in g)
        assert sorted(e for g in prim for e, _, _ in g) == list(range(8))


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("gather_once", [False, True])
def test_short_passes_run_split_experts_whole(tmp_path, world: int, gather_once: bool) -> None:
    """With split experts and expert_split_min, a pass shorter than it runs only each rank's
    primary slots, each expert on all its tokens; with moe_gather_once the pre-feed-forward norms
    sit in the gate/up rows and one normed copy is gathered. Both give one
    rank's layer, over ranks whose rows are gathered and reduce-scattered."""
    from strands_decider.backends.neuron_model import MOE_NAMES, Rank, _ffn_moe

    _tiny_checkpoint(tmp_path, moe=True)
    load = [[30, 1, 1, 1, 1, 1, 1, 9]] * 6
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 64}
    one = Rank(str(tmp_path), 1, 0, opts)
    t = 4 * world  # whole below 2 * t tokens
    split = {**opts, "expert_load": load, "expert_split": 1, "expert_split_min": 2 * t}
    split["moe_gather_once"] = gather_once
    ranks = [Rank(str(tmp_path), world, r, split) for r in range(world)]
    assert ranks[0]._moe_kw() == {
        "gather_once": gather_once,
        "primary": 8 // world,
        "split_min": 2 * t,
    }
    h = torch.randn(3 * t, 64, generator=torch.Generator().manual_seed(6))

    def run(rank, i, rows, reduce, gather):
        w = rank.layers[i]
        return _ffn_moe(
            rows,
            w["w_gu"],
            w["w_down"],
            w["ln_pre_ff"],
            w["ln_post_ff"],
            tuple(w[k] for k in MOE_NAMES),
            one.eps,
            reduce,
            gather,
            one.top_k,
            **(rank._moe_kw() or {}),
        )

    import threading

    def layer(i: int, x) -> Any:
        group, out = _Group(list(range(world))), {}

        def go(r: int) -> None:
            sl = x[r * len(x) // world : (r + 1) * len(x) // world]
            with torch.no_grad():
                out[r] = run(ranks[r], i, sl, group.scatter(r), group.gather(r))

        ts = [threading.Thread(target=go, args=(r,)) for r in range(world)]
        for th in ts:
            th.start()
        for th in ts:
            th.join()
        return torch.cat([out[r] for r in range(world)])

    for n in (t, 3 * t):  # whole, then split
        for i in range(len(one.layers)):
            with torch.no_grad():
                want = run(one, i, h[:n], lambda y: y, None)
            got = layer(i, h[:n])
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-4, atol=1e-4)


def test_gather_once_gives_the_same_decoder(tmp_path) -> None:
    """With moe_gather_once (the pre-feed-forward norms folded into the gate/up rows), a whole
    joint pass gives the rows it gives without."""
    from strands_decider.backends.neuron import pack_joint
    from strands_decider.backends.neuron_model import Rank

    _tiny_checkpoint(tmp_path, moe=True)
    rng = np.random.default_rng(8)
    state = [int(x) for x in rng.integers(1, 512, 23)]
    b = pack_joint(state, [[int(x) for x in rng.integers(1, 512, n)] for n in (5, 1, 9)], pad_id=0)
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 1024}
    with torch.no_grad():
        want = Rank(str(tmp_path), 1, 0, opts).forward(b)[0]
        got = Rank(str(tmp_path), 1, 0, {**opts, "moe_gather_once": True}).forward(b)[0]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_gather_once_in_bf16_gathers_one_normed_copy() -> None:
    """In bf16, with the pre-feed-forward norms folded into the gate/up rows, the layer gathers
    one normed copy of the rows [T, D] and the routes (float32) instead of two copies [T, 2D],
    and gives the same layer up to the folded weights' rounding."""
    from strands_decider.backends.neuron_model import MOE_NAMES, _ffn_moe

    g = torch.Generator().manual_seed(7)
    d, e, inter, k, t = 64, 8, 24, 2, 32
    seen: list = []

    def gather(x):
        seen.append(x)
        return x

    ln = 1.0 + 0.3 * torch.randn(d, generator=g)
    w = {
        "r_proj": torch.randn(d, e, generator=g),
        "r_scale": torch.ones(d),
        "r_pes": 1.0 + 0.3 * torch.rand(e, generator=g),
        "e_gu": torch.randn(d, e, 2 * inter, generator=g) * 0.1,
        "e_down": torch.randn(e, inter, d, generator=g) * 0.1,
        "ln_post_ff_1": torch.ones(d),
        "ln_post_ff_2": torch.ones(d),
        "ln_pre_ff_2": ln,
        "e_ids": torch.arange(e, dtype=torch.float32),
    }
    h = torch.randn(t, d, generator=g)
    w_gu, w_down = torch.randn(d, 2 * inter, generator=g) * 0.1, torch.randn(inter, d) * 0.1
    args = (h, w_gu, w_down, ln, torch.ones(d))
    bf = {k: v.to(torch.bfloat16) for k, v in w.items() if k != "e_ids"}
    bf["e_ids"] = w["e_ids"]
    fold = {**bf, "e_gu": (w["e_gu"] * ln[:, None, None]).to(torch.bfloat16)}
    gu = (w_gu * ln[:, None]).to(torch.bfloat16)

    def call(ws, gu_, once):
        a = (args[0].to(torch.bfloat16), gu_, w_down.to(torch.bfloat16), *args[3:])
        moe = tuple(ws[k] for k in MOE_NAMES)
        return _ffn_moe(*a, moe, 1e-6, lambda x: x, gather, k, gather_once=once).float()

    with torch.no_grad():
        ref = call(bf, w_gu.to(torch.bfloat16), False)
        got = call(fold, gu, True)
    (x2, r2), (x1, r1) = seen[:2], seen[2:]
    assert x2.shape == (t, 2 * d) and x1.shape == (t, d) and x1.dtype == torch.bfloat16
    torch.testing.assert_close(r1, r2, rtol=0, atol=0)
    assert r1.dtype == torch.float32 and r1.shape == (t, 2 * k)
    # the same layer up to bf16 rounding of the folded weights
    assert (got - ref).abs().max() < 0.05 * ref.abs().max()


def test_expert_placement_balances_and_checks_its_input() -> None:
    from strands_decider.backends.neuron_model import expert_placement

    assert expert_placement(None, 2, 8, 4) == [[[0, 1], [2, 3], [4, 5], [6, 7]]] * 2
    rng = np.random.default_rng(0)
    load = rng.pareto(1.5, (5, 128)).tolist()
    for row, ranks in zip(load, expert_placement(load, 5, 128, 8), strict=True):
        assert sorted(e for g in ranks for e in g) == list(range(128))
        assert {len(g) for g in ranks} == {16}
        per = [sum(row[e] for e in g) for g in ranks]
        contiguous = [sum(row[r * 16 : (r + 1) * 16]) for r in range(8)]
        assert max(per) <= max(contiguous)
        assert max(per) <= sum(row) / 8 + max(row)  # LPT's bound
    with pytest.raises(ValueError, match="entries"):
        expert_placement([[1.0] * 7], 1, 8, 2)
    with pytest.raises(ValueError, match="layers"):
        expert_placement([[1.0] * 8], 2, 8, 2)


def test_split_pass_state_chunks_stop_at_the_state(tmp_path) -> None:
    """The split pass's state attention in q_chunk rows (no NKI kernel): a state bucket that
    isn't a multiple of q_chunk gives the same rows as one unchunked pass."""
    from strands_decider.backends.neuron import pack
    from strands_decider.backends.neuron_model import Rank

    _tiny_checkpoint(tmp_path, moe=True)
    rng = np.random.default_rng(3)
    state = [int(x) for x in rng.integers(1, 512, 23)]
    questions = [[int(x) for x in rng.integers(1, 512, n)] for n in (5, 9)]
    b = pack(state, questions, pad_id=0, state_buckets=(24,), question_buckets=(16, 32))
    rows = []
    with torch.no_grad():
        for q_chunk in (0, 16):  # 24 state rows: chunks of 16 and 8
            opts = {
                "device": "cpu",
                "dtype": "float32",
                "compile": False,
                "max_positions": 1024,
                "q_chunk": q_chunk,
            }
            rows.append(Rank(str(tmp_path), 1, 0, opts).forward(b)[0])
    np.testing.assert_allclose(rows[1], rows[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("moe", "world", "want"), [(True, 1, 3), (True, 16, 6), (False, 1, 6)])
def test_layers_per_graph_follow_the_layout(tmp_path, moe: bool, world: int, want: int) -> None:
    """A mixture of experts runs 3 layers per joint graph on fewer than 16 ranks and 6 from 16
    (measured on the 26B-A4B: 3 is faster on one device, 6 at 16 and 64 ranks); a dense model 6;
    STRANDS_NEURON_LAYERS_PER_GRAPH (opts layers_per_graph) wins."""
    from strands_decider.backends.neuron_model import Rank

    _tiny_checkpoint(tmp_path, moe=moe)
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 64}
    # The tiny model's 4 heads and 8 experts don't split over 16 ranks: per_graph is decided
    # before the weights load, so read it from a rank whose load is cut short after that.
    import strands_decider.backends.neuron_model as nm

    class _Stop(Exception):
        pass

    def stop(*a, **k):
        raise _Stop

    orig = nm.Shards
    try:
        nm.Shards = stop  # type: ignore[assignment,misc]
        got = []
        for o in (opts, {**opts, "layers_per_graph": 2}):
            r = Rank.__new__(Rank)
            try:
                Rank.__init__(r, str(tmp_path), world, 0, o)
            except _Stop:
                pass
            got.append(r.per_graph)
    finally:
        nm.Shards = orig  # type: ignore[misc]
    assert got == [want, 2]


class _Group:
    """In-process collectives over some of the ranks, each rank a thread (sum, then each rank's
    slice; or the ranks' tensors concatenated), in the order the members are listed."""

    def __init__(self, members: list[int]):
        import threading

        self.members, self.buf = members, {}
        self.barrier = threading.Barrier(len(members))

    def _run(self, rank: int, x, fn):
        self.buf[rank] = x
        self.barrier.wait()
        out = fn([self.buf[r] for r in self.members], self.members.index(rank))
        self.barrier.wait()
        return out

    def scatter(self, rank: int):
        def f(x):
            return self._run(rank, x, lambda xs, i: torch.stack(xs).sum(0).chunk(len(xs))[i])

        return f

    def gather(self, rank: int):
        return lambda x: self._run(rank, x, lambda xs, i: torch.cat(xs))


def _threaded_ranks(path, world: int, opts: dict, batch):
    """Every rank's Rank.forward on its own thread, with _Group collectives; rank 0's rows."""
    import threading

    from strands_decider.backends.neuron_model import Rank

    ranks = [Rank(str(path), world, r, opts) for r in range(world)]
    whole = _Group(list(range(world)))
    heads = ranks[0].text.num_attention_heads
    blocks = [_Group(list(range(b * heads, (b + 1) * heads))) for b in range(world // heads)]
    same = [_Group(list(range(j, world, heads))) for j in range(heads)]
    for r, rank in enumerate(ranks):
        rank.reduce, rank.gather = whole.scatter(r), whole.gather(r)
        if rank.q_split > 1:
            b = blocks[r // heads]
            rank.row_collectives = (b.gather(r), b.scatter(r), same[r % heads].gather(r))
    out: dict[int, Any] = {}

    def run(r: int) -> None:
        with torch.no_grad():
            out[r] = ranks[r].forward(batch)[0]

    ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return ranks, out[0]


def test_ranks_of_a_head_split_its_tokens(tmp_path, monkeypatch) -> None:
    """8 ranks over 4 query heads: each head on 2 ranks. With attn_row_split, each of them
    projects and attends half the joint pass's rows (the other half's keys and values gathered
    from the head's other rank) and o_proj sums over the 4 ranks of a row block; the rows read
    are the ones every rank computing every row gives, and one rank's."""
    import torch.distributed as dist

    from strands_decider.backends.neuron import pack_many

    _tiny_checkpoint(tmp_path, moe=True)
    rng = np.random.default_rng(5)
    reqs = [
        (
            [int(x) for x in rng.integers(1, 512, n)],
            [[int(x) for x in rng.integers(1, 512, m)] for m in ms],
        )
        for n, ms in ((23, (5, 1, 9)), (17, (4, 6)))
    ]
    batch = pack_many(reqs, pad_id=0)
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 1024}
    monkeypatch.setattr(dist, "new_group", lambda ranks: None)
    from strands_decider.backends.neuron_model import Rank

    with torch.no_grad():
        want = Rank(str(tmp_path), 1, 0, opts).forward(batch)[0]
    ranks, every = _threaded_ranks(tmp_path, 8, opts, batch)
    assert ranks[0].q_split == 1
    split_opts = {**opts, "attn_row_split": True, "attn_row_split_min": 0}
    ranks, split = _threaded_ranks(tmp_path, 8, split_opts, batch)
    assert [r.q_split for r in ranks] == [2] * 8
    assert ranks[5]._row_ids  # rank 5: the second block of rows
    t = len(batch["ids"])
    assert ranks[5]._row_ids[t].tolist() == list(range(t // 2, t))
    # the same sums in another order (float32)
    np.testing.assert_allclose(split, every, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(split, want, rtol=1e-4, atol=1e-4)
    # below attn_row_split_min tokens, every rank computes every row
    ranks, _ = _threaded_ranks(tmp_path, 8, {**opts, "attn_row_split": True}, batch)
    assert t < 512 and not ranks[5]._row_ids
