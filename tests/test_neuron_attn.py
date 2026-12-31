"""prefix_bidir attention in one NKI pass (backends/neuron_attn_nki): the mask tables built from a
packing (batch_tables) are exactly the joint and split passes' masks, and the reference the kernel
is checked against equals neuron_model._attend under those masks. On a NeuronCore, the kernel
(attention_cte over the state's keys, then the merge kernel over each question's) matches the
reference, joint and split. The kernel on the NKI simulator: tools/neuron/sim_attn.py."""

from __future__ import annotations

import numpy as np
import pytest

from strands_decider.backends.neuron import pack, pack_joint

torch = pytest.importorskip("torch")


def _allowed(rows: np.ndarray, n_keys: int) -> np.ndarray:
    key = np.arange(n_keys)[None, :]
    return ((key >= rows[:, 0:1]) & (key < rows[:, 1:2])) | (
        (key >= rows[:, 2:3]) & (key < rows[:, 3:4])
    )


def _layouts():
    rng = np.random.default_rng(0)
    state = list(rng.integers(10, 1000, 700))
    qs = [list(rng.integers(10, 1000, n)) for n in (5, 1, 140, 30, 600, 12)]
    return state, qs


@pytest.mark.parametrize("joint", [True, False])
def test_tables_are_the_packed_masks(joint: bool) -> None:
    from strands_decider.backends.neuron_attn_nki import KT, P, batch_tables
    from strands_decider.backends.neuron_model import STATE

    state, qs = _layouts()
    b = pack_joint(state, qs, pad_id=0) if joint else pack(state, qs, pad_id=0)
    sb = int(b["state_bucket"])
    qid = b["qid"]
    rows, tiles, s = batch_tables(qid, sb, b["state_valid"])
    n = len(qid)
    t = sb + n
    assert float(s[0]) == len(state) and rows.shape == (-(-n // P) * P, 4)
    # Rows of the pass (the joint pass: all of them; the split pass: its question bucket).
    if joint:
        want = (qid[None, :] == STATE) | ((qid[:, None] == qid[None, :]) & (qid[None, :] >= 0))
    else:
        want = np.zeros((n, t), dtype=bool)
        want[:, :sb] = b["state_valid"][None, :]
        want[:, sb:] = (qid[:, None] == qid[None, :]) & (qid[None, :] >= 0)
    np.testing.assert_array_equal(_allowed(rows[:n], t), want)
    # Each 128-row tile's question key tiles cover exactly its rows' question keys.
    assert tiles.shape == (1, 2 * (rows.shape[0] // P))
    for i in range(rows.shape[0] // P):
        lo, hi = tiles[0, 2 * i], tiles[0, 2 * i + 1]
        r = rows[i * P : (i + 1) * P]
        q = r[r[:, 3] > r[:, 2]]
        if not len(q):
            assert lo == hi
            continue
        assert lo * KT <= q[:, 2].min() and q[:, 3].max() <= hi * KT
        assert (lo + 1) * KT > q[:, 2].min() and (hi - 1) * KT < q[:, 3].max()


def test_reference_is_attend_under_the_mask() -> None:
    from strands_decider.backends.neuron_attn_nki import batch_tables, reference
    from strands_decider.backends.neuron_model import NEG, _attend

    state, qs = _layouts()
    b = pack_joint(state, qs, pad_id=0)
    rows, _, _ = batch_tables(b["qid"], 0, b["state_valid"])
    t, ql, kvl, d = len(b["qid"]), 4, 2, 64
    g = torch.Generator().manual_seed(1)
    q = torch.randn(t, ql, d, generator=g).bfloat16().float()
    k = (torch.randn(t, kvl, d, generator=g) * 0.25).bfloat16().float()
    v = torch.randn(t, kvl, d, generator=g).bfloat16().float()
    got = reference(q.numpy(), k.numpy(), v.numpy(), rows)
    bias = torch.from_numpy(np.where(_allowed(rows[:t], t), 0.0, NEG).astype(np.float32))
    gq = ql // kvl
    qq = q.permute(1, 0, 2).reshape(kvl, gq * t, d)
    want = _attend(qq, k.permute(1, 0, 2), v.permute(1, 0, 2), bias.repeat(gq, 1))
    want = want.reshape(kvl, gq, t, d).reshape(ql, t, d).permute(1, 0, 2)
    # _attend rounds the probabilities to v's dtype (float32 here); the reference to bf16.
    assert np.abs(got - want.numpy()).max() < 2e-2


def test_tile_split_tables_give_every_core_the_same_trip_counts() -> None:
    """With the query tiles over 2 cores, tile i of core 0 and tile i of core 1 loop over the
    same key tiles (the union), and each row still sees only its own ranges."""
    from strands_decider.backends.neuron_attn_nki import attn_tables

    spans = [(0, 30, 900), (30, 700, 930), (700, 705, 1600)]
    rows1, t1 = attn_tables(705, 900, spans)
    rows2, t2 = attn_tables(705, 900, spans, tile_multiple=2)
    assert rows2.shape[0] % 256 == 0
    np.testing.assert_array_equal(rows2[: rows1.shape[0]], rows1)
    per = t2.shape[1] // 4
    for i in range(per):
        a, b = i, per + i
        assert tuple(t2[0, 2 * a : 2 * a + 2]) == tuple(t2[0, 2 * b : 2 * b + 2])
    for j in range(t1.shape[1] // 2):
        lo, hi = t1[0, 2 * j], t1[0, 2 * j + 1]
        if hi > lo:
            assert t2[0, 2 * j] <= lo and t2[0, 2 * j + 1] >= hi


@pytest.mark.neuron
@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize(("d", "ql", "kvl"), [(256, 4, 2), (512, 2, 1), (256, 1, 1), (512, 1, 1)])
def test_kernel_matches_reference_on_a_neuroncore(joint: bool, d: int, ql: int, kvl: int) -> None:
    """The kernel under torch.compile on one NeuronCore, against the numpy reference, on a packing
    with a 1-token and a 600-token question (a question across key tiles) and padding; joint, or
    the split pass's question rows after a 1,024-token state bucket. One query head (the 12B at
    TP16, E2B and E4B at TP8): at LNC=2 the query tiles split over the physical cores."""
    from neuron_support import NEURON

    if not NEURON:
        pytest.skip("needs a Trainium instance (torch_neuronx and /dev/neuron*)")
    from strands_decider.backends.neuron_attn_nki import (
        _kernel,
        batch_tables,
        reference,
        strands_attention,
    )
    from strands_decider.backends.neuron_moe_nki import lnc

    _kernel()
    state, qs = _layouts()
    b = pack_joint(state, qs, pad_id=0) if joint else pack(state, qs, pad_id=0)
    sb = int(b["state_bucket"])
    rows, tiles, s = batch_tables(b["qid"], sb, b["state_valid"], lnc() if ql % lnc() else 1)
    t = sb + len(b["qid"])
    g = torch.Generator().manual_seed(2)
    q = torch.randn(t, ql, d, generator=g).bfloat16()
    k = (torch.randn(t, kvl, d, generator=g) * (2.0 / d**0.5)).bfloat16()
    v = torch.randn(t, kvl, d, generator=g).bfloat16()
    want = reference(q.float().numpy(), k.float().numpy(), v.float().numpy(), rows, row_lo=sb)

    def f(q, k, v, rows, tiles, s):
        return strands_attention(q, k, v, rows, tiles, s, row_lo=sb, state_keys=sb)

    dev = torch.device("neuron", 0)
    fc = torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
    args = [q, k, v, *(torch.from_numpy(x) for x in (rows, tiles, s))]
    with torch.no_grad():
        got = fc(*(a.to(dev) for a in args)).cpu().float().reshape(t - sb, ql, d).numpy()
    assert np.isfinite(got).all()
    assert np.abs(got - want).max() < 3e-2


@pytest.mark.neuron
@pytest.mark.parametrize("state_keys", [0, 2048])
@pytest.mark.parametrize(("d", "ql", "kvl"), [(256, 4, 2), (512, 2, 1), (256, 1, 1)])
def test_kernel_matches_reference_on_packed_requests(
    d: int, ql: int, kvl: int, state_keys: int
) -> None:
    """Three requests in one pass (neuron.pack_many): attention_cte bounded to each row's own
    state, then the merge kernel, against the numpy reference on a NeuronCore. With state_keys,
    the states come first (states_first) and attention_cte runs over the first state_keys keys
    only (neuron_model.Rank's nki_state_keys)."""
    from neuron_support import NEURON

    if not NEURON:
        pytest.skip("needs a Trainium instance (torch_neuronx and /dev/neuron*)")
    from strands_decider.backends.neuron import pack_many
    from strands_decider.backends.neuron_attn_nki import (
        _kernel,
        batch_tables,
        reference,
        strands_attention,
    )
    from strands_decider.backends.neuron_moe_nki import lnc

    _kernel()
    rng = np.random.default_rng(4)
    reqs = [
        (list(rng.integers(10, 999, s)), [list(rng.integers(10, 999, n)) for n in qs])
        for s, qs in ((700, (5, 140)), (20, (600,)), (900, (1, 1, 30)))
    ]
    b = pack_many(reqs, pad_id=0, states_first=state_keys > 0)
    rows, tiles, s = batch_tables(b["qid"], 0, b["state_valid"], lnc() if ql % lnc() else 1)
    t = len(b["qid"])
    g = torch.Generator().manual_seed(2)
    q = torch.randn(t, ql, d, generator=g).bfloat16()
    k = (torch.randn(t, kvl, d, generator=g) * (2.0 / d**0.5)).bfloat16()
    v = torch.randn(t, kvl, d, generator=g).bfloat16()
    want = reference(q.float().numpy(), k.float().numpy(), v.float().numpy(), rows)

    def f(q, k, v, rows, tiles, s):
        return strands_attention(q, k, v, rows, tiles, s, state_keys=state_keys)

    dev = torch.device("neuron", 0)
    fc = torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
    args = [q, k, v, *(torch.from_numpy(x) for x in (rows, tiles, s))]
    with torch.no_grad():
        got = fc(*(a.to(dev) for a in args)).cpu().float().reshape(t, ql, d).numpy()
    assert np.isfinite(got).all()
    assert np.abs(got - want).max() < 3e-2
