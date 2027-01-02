"""load_backend's STRANDS_NEURON_* variables reach the Neuron workers' options. Host-only: the backend
class is replaced by a stub, so no NeuronCore or worker process is involved."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from strands_decider.backends import neuron


class _Stub:
    def __init__(self, path, *, tp, compile, max_length, opts):
        self.path, self.tp, self.opts = path, tp, opts


@pytest.mark.parametrize(("value", "threads"), [(None, None), ("1", 1), ("3", 3)])
def test_threads_reach_the_workers(monkeypatch, value, threads) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_THREADS", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_THREADS", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.tp == 2
    assert backend.opts.get("threads") == threads


def test_a_rank_process_warms_mkl_on_one_thread_first(monkeypatch) -> None:
    """host_threads makes its call into MKL's vector math (VML) on one thread, then sets the
    rank's thread count: a process's first VML call on several threads can compute one
    thread's chunk at reduced accuracy, and a rank's first is its rope tables' cos."""
    import torch

    from strands_decider.backends.neuron_model import host_threads

    calls: list[tuple[str, int]] = []
    threads = {"n": torch.get_num_threads()}
    real_set, real_cos = torch.set_num_threads, torch.Tensor.cos

    def set_threads(n: int) -> None:
        threads["n"] = n
        calls.append(("threads", n))
        real_set(n)

    def cos(x: torch.Tensor) -> torch.Tensor:
        calls.append(("cos", threads["n"]))
        return real_cos(x)

    before = torch.get_num_threads()
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    monkeypatch.setattr(torch.Tensor, "cos", cos)
    try:
        host_threads(7)
    finally:
        real_set(before)
    assert calls == [("threads", 1), ("cos", 1), ("threads", 7)], calls


def test_worker_main_warms_mkl_before_it_loads_the_model(monkeypatch) -> None:
    """worker_main calls host_threads with the rank's thread count before it builds Rank, whose
    rope tables are the process's first large vector-math call."""
    import torch

    from strands_decider.backends import neuron_model

    calls: list[object] = []

    def rank(*args: object) -> None:
        calls.append("Rank")
        raise RuntimeError("no model in this test")

    monkeypatch.setattr(neuron_model, "host_threads", lambda n: calls.append(n))
    monkeypatch.setattr(neuron_model, "Rank", rank)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR"):
        monkeypatch.setenv(name, "")  # worker_main sets them: restored after the test
    sent: list[tuple] = []
    with torch.enable_grad():  # worker_main turns grad off: restored here
        neuron_model.worker_main(0, 1, "", "", {"threads": 3}, SimpleNamespace(send=sent.append))
    assert calls == [3, "Rank"]
    assert [m[0] for m in sent] == ["error"] and "no model in this test" in sent[0][-1]


def test_fine_buckets(monkeypatch) -> None:
    """STRANDS_NEURON_BUCKETS=fine reaches the backend; the fine list pads a 5,000-token joint
    prompt to 5,120 (as the default does) and a 6,300-token one to 6,400 (default: 7,168)."""
    from strands_decider.backends import neuron

    seen = {}

    class _Stub:
        def __init__(self, path, *, tp, compile, max_length, opts):
            seen.update(opts)

    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    monkeypatch.setenv("STRANDS_NEURON_BUCKETS", "fine")
    neuron.load_backend("unused", compile=False)
    assert seen.get("fine_buckets") is True
    fine = neuron.TOKEN_BUCKETS_FINE
    assert list(fine) == sorted(set(fine)) and fine[-1] == neuron.TOKEN_BUCKETS[-1]
    for n, want_fine, want_default in ((5000, 5120, 5120), (6300, 6400, 7168)):
        qs = [[1] * (n - 10)]
        assert (
            int(neuron.pack_joint([1] * 10, qs, pad_id=0, token_buckets=fine)["question_bucket"])
            == want_fine
        )
        assert int(neuron.pack_joint([1] * 10, qs, pad_id=0)["question_bucket"]) == want_default


@pytest.mark.parametrize(
    ("kernel", "kernel_min", "want"),
    [
        (None, None, {}),
        ("1", None, {"mlp_kernel": True}),
        ("1", "0", {"mlp_kernel": True, "mlp_kernel_min": 0}),
    ],
)
def test_mlp_kernel_reaches_the_workers(monkeypatch, kernel, kernel_min, want) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    for name, value in (
        ("STRANDS_NEURON_MLP_KERNEL", kernel),
        ("STRANDS_NEURON_MLP_KERNEL_MIN", kernel_min),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    backend = neuron.load_backend("unused", compile=False)
    got = {k: backend.opts[k] for k in ("mlp_kernel", "mlp_kernel_min") if k in backend.opts}
    assert got == want


def test_kernel_layout_weights_below_the_threshold_match_the_default_mlp() -> None:
    """With the MLP kernel on, gate and up are stored [2, in, out]; on a bucket below the kernel's
    threshold they run as two matmuls, which must equal the default [in, 2 * out] layout."""
    import torch

    from strands_decider.backends.neuron_model import _mlp_half

    g = torch.Generator().manual_seed(0)
    t, d, i = 7, 16, 24
    h, attn = torch.randn(t, d, generator=g), torch.randn(t, d, generator=g)
    w_o, w_down = torch.randn(d, d, generator=g), torch.randn(i, d, generator=g)
    gate, up = torch.randn(d, i, generator=g), torch.randn(d, i, generator=g)
    norms = [torch.rand(d, generator=g) for _ in range(3)]
    scalar = torch.tensor(0.5)

    def run(w_gu):
        return _mlp_half(h, attn, w_o, w_gu, w_down, *norms, scalar, 1e-6, lambda x: x)

    default = run(torch.cat([gate, up], 1))
    stacked = run(torch.stack([gate, up]))
    torch.testing.assert_close(stacked, default, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("value", [None, "21100"])
def test_the_old_process_group_port_is_accepted_and_ignored(monkeypatch, value) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_PORT", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_PORT", value)
    backend = neuron.load_backend("unused", compile=False)
    assert "port" not in backend.opts


@pytest.mark.parametrize(("value", "routed_min"), [(None, None), ("2048", 2048), ("0", 0)])
def test_moe_routed_reaches_the_workers(monkeypatch, value, routed_min) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_MOE_ROUTED", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_MOE_ROUTED", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.opts.get("moe_routed_min") == routed_min


@pytest.mark.parametrize(
    ("joint", "joint_min", "want"),
    [
        (None, None, {}),
        ("0", None, {"nki_joint": False}),
        ("1", "4096", {"nki_joint": True, "nki_joint_min": 4096}),
    ],
)
def test_nki_joint_reaches_the_workers(monkeypatch, joint, joint_min, want) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    for k, v in (("STRANDS_NEURON_NKI_JOINT", joint), ("STRANDS_NEURON_NKI_JOINT_MIN", joint_min)):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    backend = neuron.load_backend("unused", compile=False)
    got = {k: backend.opts[k] for k in ("nki_joint", "nki_joint_min") if k in backend.opts}
    assert got == want


@pytest.mark.parametrize(("value", "want"), [(None, None), ("0", 0), ("4", 4)])
def test_host_blas_threads_reach_the_backend(monkeypatch, value, want) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_HOST_BLAS_THREADS", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_HOST_BLAS_THREADS", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.opts.get("host_blas_threads") == want


def test_host_blas_limit_caps_the_readout_only() -> None:
    """The readout's matmul runs on one BLAS thread, and the process's pool is as it was before
    and after it (the cap is scoped to the readout, not process-wide)."""
    threadpoolctl = pytest.importorskip("threadpoolctl")

    def blas() -> list[int]:
        return [
            p["num_threads"] for p in threadpoolctl.threadpool_info() if p["user_api"] == "blas"
        ]

    before = blas()
    seen: list[list[int]] = []
    a, b = np.ones((4, 8)), np.ones((8, 3))

    class Spy(np.ndarray):
        def __matmul__(self, other):  # type: ignore[override]
            seen.append(blas())
            return np.asarray(self) @ other

    capped = neuron._HostBlas(1)
    out = capped.matmul(a.view(Spy), b)
    assert np.array_equal(out, a @ b)
    assert seen and seen[0] and all(n == 1 for n in seen[0])
    assert blas() == before
    seen.clear()
    neuron._HostBlas(0).matmul(a.view(Spy), b)
    assert seen == [before]


def test_host_blas_without_threadpoolctl_says_so_once(monkeypatch, caplog) -> None:
    """Without threadpoolctl the cap can't apply: one warning per process, and the readout
    still runs."""
    import builtins
    import logging

    real = builtins.__import__

    def no_tpc(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "threadpoolctl":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_tpc)
    monkeypatch.setattr(neuron._HostBlas, "warned", False)
    with caplog.at_level(logging.WARNING, logger=neuron.__name__):
        first = neuron._HostBlas(1)
        neuron._HostBlas(1)
        neuron._HostBlas(0)
    assert len([r for r in caplog.records if "threadpoolctl" in r.getMessage()]) == 1
    assert np.array_equal(first.matmul(np.eye(2), np.ones((2, 2))), np.ones((2, 2)))


@pytest.mark.parametrize(
    ("env", "want"), [({}, 4352), ({"STRANDS_NEURON_NKI_JOINT_MIN": "1024"}, 1024)]
)
def test_the_nki_joint_threshold_follows_the_base_model(tmp_path, monkeypatch, env, want) -> None:
    """A checkpoint in neuron.NKI_JOINT_MIN gets its threshold by default; the variable wins, and
    other checkpoints keep the backend's own default (no option set)."""
    import json

    from core_support import decision_config_fixture

    config = decision_config_fixture()
    config["provenance"] = {**config["provenance"], "base_model": "example/base"}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setattr(neuron, "NKI_JOINT_MIN", {"example/base": 4352})
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.delenv("STRANDS_NEURON_NKI_JOINT_MIN", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert neuron.load_backend(str(tmp_path), compile=False).opts["nki_joint_min"] == want
    monkeypatch.setattr(neuron, "NKI_JOINT_MIN", {})
    if not env:
        assert "nki_joint_min" not in neuron.load_backend(str(tmp_path), compile=False).opts


@pytest.mark.parametrize(
    ("base", "env", "want"),
    [
        ("google/gemma-4-26B-A4B-it", None, (None, 4352)),
        ("google/gemma-4-31B-it", None, (None, 4352)),
        ("google/gemma-4-E2B-it", None, (4352, None)),  # NKI_JOINT_MIN: from 4,352 at every layout
        ("google/gemma-4-E4B-it", None, (4352, None)),
        ("example/unmeasured", None, (None, None)),
        ("google/gemma-4-26B-A4B-it", "1024", (1024, None)),
    ],
)
def test_the_tile_split_threshold_follows_the_base_model(tmp_path, monkeypatch, base, env, want):
    """The 26B-A4B and the 31B (and their fine-tunes) start NKI joint attention at 4,352 tokens where
    the kernel splits query tiles (one head per rank), and keep the default elsewhere; the
    variable wins over both."""
    import json

    from core_support import decision_config_fixture

    config = decision_config_fixture()
    config["provenance"] = {**config["provenance"], "base_model": base}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    if env is None:
        monkeypatch.delenv("STRANDS_NEURON_NKI_JOINT_MIN", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_NKI_JOINT_MIN", env)
    opts = neuron.load_backend(str(tmp_path), compile=False).opts
    assert (opts.get("nki_joint_min"), opts.get("nki_joint_min_tile_split")) == want


@pytest.mark.parametrize(
    ("base", "lnc", "tp", "env", "want"),
    [
        ("google/gemma-4-26B-A4B-it", "1", "8", None, (512, 4096)),
        ("google/gemma-4-26B-A4B-it", "2", "4", None, ()),  # not measured there
        ("google/gemma-4-26B-A4B-it", "1", "64", None, ()),
        ("google/gemma-4-26B-A4B-it", "2", "64", None, ()),  # 1 x 64, the latency layout
        ("google/gemma-4-31B-it", "1", "8", None, ()),
        ("google/gemma-4-31B-it", "2", "4", None, (512, 4096)),  # 16 x 4
        ("google/gemma-4-12B-it", "2", "2", None, (512, 4096)),  # 32 x 2
        ("google/gemma-4-12B-it", "2", "16", None, ()),
        ("google/gemma-4-E4B-it", "2", "4", None, ()),  # measured, lost
        ("google/gemma-4-26B-A4B-it", "1", "8", "0", ()),
        ("google/gemma-4-26B-A4B-it", "2", "4", "1024,2048", (1024, 2048)),
    ],
)
def test_the_state_key_ladder_follows_the_layout(tmp_path, monkeypatch, base, lnc, tp, env, want):
    """The state-key ladder is on by default where it measured faster (the 26B-A4B at 8 cores,
    LNC=1; the 31B at 4 cores and the 12B at 2, LNC=2); the variable wins, and 0 turns it off."""
    import json

    from core_support import decision_config_fixture

    config = decision_config_fixture()
    config["provenance"] = {**config["provenance"], "base_model": base}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", tp)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
    if env is None:
        monkeypatch.delenv("STRANDS_NEURON_NKI_STATE_KEYS", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_NKI_STATE_KEYS", env)
    assert neuron.load_backend(str(tmp_path), compile=False).opts["nki_state_keys"] == want


@pytest.mark.parametrize(("heads", "world", "want"), [(4, 4, 4352), (4, 2, 3072), (4, 1, 3072)])
def test_a_rank_takes_the_tile_split_threshold_only_with_one_head(
    tmp_path, monkeypatch, heads, world, want
) -> None:
    """At LNC=2 a rank with one query head (4 heads over 4 ranks) splits query tiles and takes
    nki_joint_min_tile_split; with 2 or 4 heads it keeps the default (3,072)."""
    pytest.importorskip("transformers")
    from decision_support import GEMMA4_VISION, model_checkpoint

    from strands_decider.backends.neuron_model import Rank

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    path = model_checkpoint(
        tmp_path / "ckpt",
        GEMMA4_VISION,
        text={
            "vocab_size": 262144,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": heads,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "head_dim": 128,
            "global_head_dim": 128,
        },
    )
    import json

    from safetensors import safe_open

    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        index = {"weight_map": dict.fromkeys(f.keys(), "model.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 1024}
    rank = Rank(str(path), world, 0, {**opts, "nki_joint_min_tile_split": 4352})
    assert rank.nki_joint_min == want


@pytest.mark.parametrize(
    ("base", "env", "want"),
    [
        ("google/gemma-4-E2B-it", None, {1: 0}),  # NKI_JOINT_MIN_BY_LNC: off at LNC=1
        ("google/gemma-4-E4B-it", None, None),
        ("google/gemma-4-26B-A4B-it", None, None),
        ("google/gemma-4-E2B-it", "min=2048", None),  # the variables win at every LNC
        ("google/gemma-4-E2B-it", "joint=1", None),
    ],
)
def test_the_per_lnc_threshold_follows_the_base_model(tmp_path, monkeypatch, base, env, want):
    """E2B (and its fine-tunes) take neuron.NKI_JOINT_MIN_BY_LNC's LNC=1 entry beside its
    4,352; STRANDS_NEURON_NKI_JOINT_MIN, or STRANDS_NEURON_NKI_JOINT, replaces it."""
    import json

    from core_support import decision_config_fixture

    config = decision_config_fixture()
    config["provenance"] = {**config["provenance"], "base_model": base}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.delenv("STRANDS_NEURON_NKI_JOINT_MIN", raising=False)
    monkeypatch.delenv("STRANDS_NEURON_NKI_JOINT", raising=False)
    if env is not None:
        name, value = env.split("=")
        monkeypatch.setenv(f"STRANDS_NEURON_NKI_JOINT{'_MIN' if name == 'min' else ''}", value)
    assert (
        neuron.load_backend(str(tmp_path), compile=False).opts.get("nki_joint_min_by_lnc") == want
    )


@pytest.mark.parametrize(
    ("on", "lnc", "tiles", "opts", "want"),
    [
        # The backend's defaults, by LNC.
        (True, 1, 1, {}, (True, 2048)),
        (True, 2, 1, {}, (True, 3072)),
        # STRANDS_NEURON_NKI_JOINT_MIN (nki_joint_min) over the default.
        (True, 2, 1, {"nki_joint_min": 128}, (True, 128)),
        # The tile split's own threshold, only where the rank splits its query tiles.
        (True, 2, 2, {"nki_joint_min_tile_split": 4352}, (True, 4352)),
        (True, 2, 1, {"nki_joint_min_tile_split": 4352}, (True, 3072)),
        # The LNC's own entry wins over both; 0 turns the kernel off, only at that LNC.
        (True, 1, 1, {"nki_joint_min": 4352, "nki_joint_min_by_lnc": {1: 0}}, (False, 0)),
        (True, 2, 1, {"nki_joint_min": 4352, "nki_joint_min_by_lnc": {1: 0}}, (True, 4352)),
        (
            True,
            2,
            2,
            {"nki_joint_min_tile_split": 4352, "nki_joint_min_by_lnc": {2: 5000}},
            (True, 5000),
        ),
        # A rank that can't run it stays off whatever the thresholds say.
        (False, 2, 1, {"nki_joint_min": 128}, (False, 128)),
    ],
)
def test_a_rank_takes_its_lncs_threshold(on, lnc, tiles, opts, want) -> None:
    """nki_joint_choice: the default by LNC, then nki_joint_min, then the tile split's threshold,
    then the LNC's own entry, where 0 turns NKI joint attention off."""
    from strands_decider.backends.neuron_model import nki_joint_choice

    assert nki_joint_choice(on, lnc, tiles, opts) == want


def test_a_rank_asks_nki_joint_choice(tmp_path, monkeypatch) -> None:
    """Rank takes its NKI joint setting from nki_joint_choice, with its own LNC and tile split."""
    pytest.importorskip("transformers")
    from decision_support import GEMMA4_VISION, model_checkpoint

    from strands_decider.backends import neuron_model
    from strands_decider.backends.neuron_model import Rank

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    path = model_checkpoint(
        tmp_path / "ckpt",
        GEMMA4_VISION,
        text={
            "vocab_size": 262144,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "head_dim": 128,
            "global_head_dim": 128,
        },
    )
    import json

    from safetensors import safe_open

    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        index = {"weight_map": dict.fromkeys(f.keys(), "model.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    seen = []

    def choice(on, lnc, tiles, opts):
        seen.append((on, lnc, tiles))
        return False, 1234

    monkeypatch.setattr(neuron_model, "nki_joint_choice", choice)
    opts = {"device": "cpu", "dtype": "float32", "compile": False, "max_positions": 1024}
    rank = Rank(str(path), 1, 0, {**opts, "nki_joint_min": 4352})
    assert seen == [(False, 1, 1)]  # a CPU rank: never on
    assert (rank.nki_joint, rank.nki_joint_min) == (False, 1234)


@pytest.mark.parametrize(
    ("base", "on"),
    [
        ("google/gemma-4-26B-A4B-it", True),
        ("google/gemma-4-31B-it", True),
        ("google/gemma-4-E2B-it", True),
        ("google/gemma-4-12B-it", True),
        ("example/unmeasured", False),
    ],
)
def test_measured_defaults_follow_the_base_model(tmp_path, base, on) -> None:
    """The defaults scoped to measured checkpoints (neuron.MEASURED) are on for the base models
    they were measured on and off for the others; a directory without a decision_config.json
    gets them off."""
    import json

    from core_support import decision_config_fixture

    config = decision_config_fixture()
    config["provenance"] = {**config["provenance"], "base_model": base}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    for feature, bases in neuron.MEASURED.items():
        assert neuron.measured_default(str(tmp_path), feature) is (base in bases), feature
    assert neuron.measured_default(str(tmp_path), "nki_joint") is on
    assert not neuron.measured_default(str(tmp_path / "missing"), "nki_joint")


@pytest.mark.parametrize(
    ("env", "want"),
    [
        ({}, {"max_requests_per_pass": 8}),
        ({"STRANDS_NEURON_MAX_REQUESTS_PER_PASS": "1"}, {"max_requests_per_pass": 1}),
        (
            {"STRANDS_NEURON_PACK_MAX_TOKENS": "2048", "STRANDS_NEURON_PACK_WAIT_MS": "2.5"},
            {"max_requests_per_pass": 8, "pack_max_tokens": 2048, "pack_wait_ms": 2.5},
        ),
    ],
)
def test_packing_variables_reach_the_backend(monkeypatch, env, want) -> None:
    """Cross-request packing is on by default (8 requests per pass) for the checkpoints it was
    measured on; its variables reach the backend's options."""
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setattr(neuron, "measured_default", lambda path, feature: True)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    for k in (
        "STRANDS_NEURON_MAX_REQUESTS_PER_PASS",
        "STRANDS_NEURON_PACK_MAX_TOKENS",
        "STRANDS_NEURON_PACK_WAIT_MS",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    opts = neuron.load_backend("unused", compile=False).opts
    assert {k: opts[k] for k in want} == want


def test_packing_is_off_by_default_for_unmeasured_checkpoints(monkeypatch) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setattr(neuron, "measured_default", lambda path, feature: False)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.delenv("STRANDS_NEURON_MAX_REQUESTS_PER_PASS", raising=False)
    assert neuron.load_backend("unused", compile=False).opts["max_requests_per_pass"] == 1
    monkeypatch.setenv("STRANDS_NEURON_MAX_REQUESTS_PER_PASS", "8")
    assert neuron.load_backend("unused", compile=False).opts["max_requests_per_pass"] == 8


@pytest.mark.parametrize(
    ("measured", "env", "want"),
    [
        (True, {}, {"moe_gather_once": True}),
        (True, {"STRANDS_NEURON_MOE_GATHER_ONCE": "0"}, {"moe_gather_once": False}),
        (False, {}, {"moe_gather_once": False}),
        (False, {"STRANDS_NEURON_MOE_GATHER_ONCE": "1"}, {"moe_gather_once": True}),
        (True, {"STRANDS_NEURON_EXPERT_LOAD": "L"}, {"expert_split_min": 2048}),
        (
            True,
            {"STRANDS_NEURON_EXPERT_LOAD": "L", "STRANDS_NEURON_EXPERT_SPLIT_MIN": "0"},
            {"expert_split_min": 0},
        ),
    ],
)
def test_moe_variables_reach_the_backend(tmp_path, monkeypatch, measured, env, want) -> None:
    """One gathered copy of the MoE input is on by default where measured, and split experts run
    whole below 2,048 tokens by default; the variables win."""
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setattr(neuron, "measured_default", lambda path, feature: measured)
    monkeypatch.setattr(neuron, "read_expert_load", lambda path: [[1.0]])
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    for k in (
        "STRANDS_NEURON_MOE_GATHER_ONCE",
        "STRANDS_NEURON_EXPERT_LOAD",
        "STRANDS_NEURON_EXPERT_SPLIT_MIN",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    opts = neuron.load_backend("unused", compile=False).opts
    assert {k: opts[k] for k in want} == want


@pytest.mark.parametrize(
    ("base", "env", "want"),
    [
        ("google/gemma-4-31B-it", {}, 2048),
        ("google/gemma-4-31B-it", {"STRANDS_NEURON_PACK_MAX_TOKENS": "4096"}, 4096),
        ("google/gemma-4-26B-A4B-it", {}, 8192),
        ("google/gemma-4-E2B-it", {}, None),
    ],
)
def test_the_pack_budget_follows_the_base_model(tmp_path, monkeypatch, base, env, want) -> None:
    """The 31B packs into 2,048-token passes by default and the 26B-A4B into 8,192
    (neuron.PACK_MAX_TOKENS); the variable wins, and other checkpoints keep the backend's own
    4,096."""
    import json

    from core_support import decision_config_fixture

    config = decision_config_fixture()
    config["provenance"] = {**config["provenance"], "base_model": base}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.delenv("STRANDS_NEURON_PACK_MAX_TOKENS", raising=False)
    monkeypatch.delenv("STRANDS_NEURON_MAX_REQUESTS_PER_PASS", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    opts = neuron.load_backend(str(tmp_path), compile=False).opts
    assert opts["max_requests_per_pass"] == 8
    assert opts.get("pack_max_tokens") == want


@pytest.mark.parametrize("tokens", [0, 99999])
def test_pack_max_tokens_must_fit_the_largest_joint_bucket(tmp_path, monkeypatch, tokens) -> None:
    """With packing on, STRANDS_NEURON_PACK_MAX_TOKENS past the largest joint bucket (or not
    positive) is refused when the backend is built, before any worker starts. With packing off
    it is unused, and not checked."""
    pytest.importorskip("transformers")
    import multiprocessing

    from decision_support import model_checkpoint

    path = model_checkpoint(tmp_path / "ckpt")
    with pytest.raises(ValueError, match="PACK_MAX_TOKENS"):
        neuron.NeuronBackend(
            str(path),
            tp=1,
            compile=False,
            opts={"pack_max_tokens": tokens, "max_requests_per_pass": 8, "applies_readout": False},
        )

    class _Proc:  # no worker starts
        def __init__(self, target, args, daemon):
            pass

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(multiprocessing.get_context("spawn"), "Process", _Proc)
    monkeypatch.setattr(neuron.NeuronBackend, "_get", lambda self, timeout: ("ready",))
    b = neuron.NeuronBackend(
        str(path),
        tp=1,
        compile=False,
        opts={"pack_max_tokens": tokens, "max_requests_per_pass": 1, "applies_readout": False},
    )
    b.close()


@pytest.mark.parametrize(
    ("value", "want"),
    [
        (None, None),
        ("", None),
        ("0", 0),
        ("4096", 4096),
        ("131072", 131072),
        (str(32 << 20), 32 << 20),
    ],
)
def test_mmap_threshold_reaches_the_workers(monkeypatch, value, want) -> None:
    """The variable reaches the ranks' options; unset, load_backend leaves the default to
    NeuronBackend (1 MiB, below)."""
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_MMAP_THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_MMAP_THRESHOLD", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.opts.get("mmap_threshold") == want


@pytest.mark.parametrize(
    "value", ["1", "4095", str((32 << 20) + 1), str(1 << 31), str(1 << 32), "-1", "1M"]
)
def test_an_mmap_threshold_glibc_would_refuse_stops_the_load(monkeypatch, value) -> None:
    """Outside 0 and 4 KiB..32 MiB glibc ignores the value without a message (and ctypes wraps
    2^32 to 0), so load_backend refuses it with one, before any rank starts."""
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_MMAP_THRESHOLD", value)
    with pytest.raises(ValueError, match="STRANDS_NEURON_MMAP_THRESHOLD must be"):
        neuron.load_backend("unused", compile=False)


@pytest.mark.parametrize(("opts", "want"), [({}, 1 << 20), ({"mmap_threshold": 0}, 0)])
def test_a_backend_built_directly_fixes_the_threshold_too(tmp_path, monkeypatch, opts, want):
    """NeuronBackend itself defaults the ranks' threshold to 1 MiB, so code that builds it without
    load_backend (most device tests) gets it too; it checks a value it is given."""
    import json

    import transformers
    from core_support import decision_config_fixture

    from strands_decider import core

    text = SimpleNamespace(pad_token_id=0)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda path: SimpleNamespace(get_text_config=lambda: text),
    )
    (tmp_path / "decision_config.json").write_text(json.dumps(decision_config_fixture()))
    monkeypatch.setattr(core, "load_readout", lambda path: np.ones((255, 2), np.float32))
    import multiprocessing

    started = []

    class _Stop(Exception):
        pass

    def process(target, args, daemon):  # the ranks' options, then no rank at all
        started.append(args[4])
        raise _Stop

    ctx = multiprocessing.get_context("spawn")
    monkeypatch.setattr(
        multiprocessing,
        "get_context",
        lambda method: SimpleNamespace(Process=process, Pipe=ctx.Pipe, Queue=ctx.Queue),
    )
    with pytest.raises(_Stop):
        neuron.NeuronBackend(str(tmp_path), tp=1, compile=False, opts=opts)
    assert started[0]["mmap_threshold"] == want
    with pytest.raises(ValueError, match="STRANDS_NEURON_MMAP_THRESHOLD must be"):
        neuron.NeuronBackend(str(tmp_path), tp=1, compile=False, opts={"mmap_threshold": 1 << 31})


_MALLOC_PROBE = """
import ctypes, sys

class Info(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd",
        "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]

libc = ctypes.CDLL("libc.so.6")
libc.mallinfo2.restype = Info
libc.malloc.restype = ctypes.c_void_p
libc.free.argtypes = [ctypes.c_void_p]
if sys.argv[1] == "1":
    from strands_decider.backends.neuron_model import _host_malloc
    _host_malloc(1 << 20)
libc.free(libc.malloc(16 << 20))  # glibc's own threshold rises to 16 MiB with this
before = libc.mallinfo2().hblkhd
p = libc.malloc(8 << 20)
print(libc.mallinfo2().hblkhd - before)
"""


@pytest.mark.parametrize(("fixed", "mmapped"), [(False, False), (True, True)])
def test_host_malloc_sends_large_blocks_to_mmap(fixed, mmapped) -> None:
    """With the threshold fixed at 1 MiB, a freed 16 MiB block doesn't raise it and the next 8 MiB
    allocation is its own mapping; with glibc's default it comes from the heap. In a fresh process
    (an earlier test's free heap chunks would serve it first). glibc only."""
    import platform
    import subprocess
    import sys

    if platform.system() != "Linux" or platform.libc_ver()[0] != "glibc":
        pytest.skip("glibc only")
    out = subprocess.run(
        [sys.executable, "-c", _MALLOC_PROBE, "1" if fixed else "0"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert (int(out) >= 8 << 20) is mmapped


def test_host_malloc_raises_when_glibc_refuses_the_value(monkeypatch) -> None:
    """When mallopt returns 0 (glibc 2.35+ does for a threshold above 32 MiB; older ones take any
    value), the rank raises, which worker_main reports as a start error with the value, instead
    of running on glibc's default. mallopt is a stub here, so this process's allocator is left
    alone."""
    import ctypes

    from strands_decider.backends import neuron_model

    calls: list[tuple[int, int]] = []

    def mallopt(param, value):
        calls.append((param, value.value))
        return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace(mallopt=mallopt))
    with pytest.raises(ValueError, match="glibc refused an mmap threshold of 67108864 bytes"):
        neuron_model._host_malloc(64 << 20)
    assert calls == [(-3, 64 << 20)]


@pytest.mark.parametrize(
    ("base", "env", "want"),
    [
        ("google/gemma-4-26B-A4B-it", {}, neuron.COMPILER_FLAGS["google/gemma-4-26B-A4B-it"]),
        ("google/gemma-4-26B-A4B-it", {"STRANDS_NEURON_CC_FLAGS": ""}, None),
        ("google/gemma-4-26B-A4B-it", {"STRANDS_NEURON_CC_FLAGS": "-O1"}, "-O1"),
        ("google/gemma-4-26B-A4B-it", {"NEURON_CC_FLAGS": "--auto-cast=none"}, None),
        ("google/gemma-4-E2B-it", {}, neuron.CC_FLAGS_NEW),
        ("google/gemma-4-E4B-it", {}, neuron.CC_FLAGS_NEW),
        ("google/gemma-4-E2B-it", {"STRANDS_NEURON_CC_FLAGS": ""}, None),
        ("google/gemma-4-12B-it", {}, None),
        ("google/gemma-4-31B-it", {}, None),
        ("google/gemma-4-12B-it", {"STRANDS_NEURON_CC_OVERLAP": "1"}, neuron.CC_FLAGS),
        ("google/gemma-4-E2B-it", {"NEURON_LOGICAL_NC_CONFIG": "1"}, None),  # lost at LNC=1
        ("google/gemma-4-E2B-it", {"NEURON_LOGICAL_NC_CONFIG": "2"}, neuron.CC_FLAGS_NEW),
        (
            "google/gemma-4-E2B-it",
            {"NEURON_LOGICAL_NC_CONFIG": "1", "STRANDS_NEURON_CC_FLAGS": "-O1"},
            "-O1",
        ),
        ("google/gemma-4-E4B-it", {"NEURON_LOGICAL_NC_CONFIG": "1"}, neuron.CC_FLAGS_NEW),
    ],
)
def test_the_compiler_flags_follow_the_base_model(tmp_path, monkeypatch, base, env, want) -> None:
    """The 26B-A4B, E2B and E4B compile with neuron.COMPILER_FLAGS by default (E2B at LNC=1 with
    none, COMPILER_FLAGS_BY_LNC); STRANDS_NEURON_CC_FLAGS replaces them ("" for none),
    NEURON_CC_FLAGS (the compiler's own variable, read by the ranks) leaves them unset, and the 12B
    and the 31B compile with none unless STRANDS_NEURON_CC_OVERLAP=1."""
    import json

    from core_support import decision_config_fixture

    config = decision_config_fixture()
    config["provenance"] = {**config["provenance"], "base_model": base}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    for k in (
        "NEURON_CC_FLAGS",
        "STRANDS_NEURON_CC_FLAGS",
        "STRANDS_NEURON_CC_OVERLAP",
        "NEURON_LOGICAL_NC_CONFIG",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    opts = neuron.load_backend(str(tmp_path), compile=False).opts
    assert opts["env"].get("NEURON_CC_FLAGS") == want


@pytest.mark.parametrize(
    ("value", "want"),
    [(None, None), ("64", 64), ("32", 32), ("0", None)],
)
def test_the_routed_experts_stop_at_a_world_size(monkeypatch, value, want) -> None:
    """STRANDS_NEURON_MOE_ROUTED_MAX_WORLD reaches the workers (no limit unless set; 0: none)."""
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_MOE_ROUTED", "768")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_MOE_ROUTED_MAX_WORLD", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_MOE_ROUTED_MAX_WORLD", value)
    opts = neuron.load_backend("unused", compile=False).opts
    assert opts["moe_routed_min"] == 768
    assert opts.get("moe_routed_max_world") == want
