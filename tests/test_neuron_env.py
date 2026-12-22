"""load_backend's STRANDS_NEURON_* variables reach the Neuron workers' options. Host-only: the backend
class is replaced by a stub, so no NeuronCore or worker process is involved."""

from __future__ import annotations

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


def test_host_blas_limit_caps_the_pool() -> None:
    """_limit_host_blas(1) leaves numpy's BLAS with one thread (when threadpoolctl is present)."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    before = threadpoolctl.threadpool_info()
    try:
        neuron._limit_host_blas(1)
        blas = [p for p in threadpoolctl.threadpool_info() if p["user_api"] == "blas"]
        assert blas and all(p["num_threads"] == 1 for p in blas)
    finally:
        for p in before:
            if p["user_api"] == "blas":
                threadpoolctl.threadpool_limits(limits=p["num_threads"], user_api="blas")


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
    ("base", "env", "want"),
    [
        ("google/gemma-4-31B-it", {}, 2048),
        ("google/gemma-4-31B-it", {"STRANDS_NEURON_PACK_MAX_TOKENS": "4096"}, 4096),
        ("google/gemma-4-26B-A4B-it", {}, None),
    ],
)
def test_the_pack_budget_follows_the_base_model(tmp_path, monkeypatch, base, env, want) -> None:
    """The 31B packs into 2,048-token passes by default (neuron.PACK_MAX_TOKENS); the variable
    wins, and other checkpoints keep the backend's own 4,096."""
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
def test_pack_max_tokens_must_fit_the_largest_joint_bucket(tmp_path, tokens) -> None:
    """STRANDS_NEURON_PACK_MAX_TOKENS past the largest joint bucket (or not positive) is refused
    when the backend is built, before any worker starts."""
    pytest.importorskip("transformers")
    from decision_support import model_checkpoint

    path = model_checkpoint(tmp_path / "ckpt")
    with pytest.raises(ValueError, match="PACK_MAX_TOKENS"):
        neuron.NeuronBackend(
            str(path),
            tp=1,
            compile=False,
            opts={"pack_max_tokens": tokens, "applies_readout": False},
        )


@pytest.mark.parametrize(("value", "want"), [(None, 1 << 20), ("0", 0), ("131072", 131072)])
def test_mmap_threshold_reaches_the_workers(monkeypatch, value, want) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_MMAP_THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_MMAP_THRESHOLD", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.opts["mmap_threshold"] == want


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
