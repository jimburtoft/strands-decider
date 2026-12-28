"""Shared test setup.

Keeps the suite quiet and deterministic: the Hub's progress bars and warnings
otherwise bury the actual test output, and an unseeded torch makes every test that
draws random tensors produce different numbers run to run.
"""

from __future__ import annotations

import glob
import os

import pytest

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# The Neuron kernel tests that open a NeuronCore in the pytest process itself (IN_PROCESS: they
# open neuron:0) hold that core until the process exits, and the backend tests' ranks take up to
# four cores from the first one in STRANDS_NEURON_CORES (default 0, also when it is empty), or
# STRANDS_NEURON_TP for the real-checkpoint test. So that neither waits on the other in any test
# order:
# - the kernel tests take the core just past those (first + max(4, STRANDS_NEURON_TP)) when the
#   instance has it (counted at LNC=2 unless NEURON_LOGICAL_NC_CONFIG says otherwise), else the
#   first one;
# - and they run after every other test (pytest_collection_modifyitems below), so the backend
#   tests' ranks never start while the pytest process holds a core, whatever order the files are
#   given in or a random-order plugin draws.
# NEURON_RT_VISIBLE_CORES is set before torch-neuronx is imported (the runtime reads it once);
# one already set is left alone.
IN_PROCESS = ("test_neuron_attn.py", "test_neuron_moe_routed.py")
BACKEND_CORES = 4  # the most cores a backend test's ranks take (tests/test_backend_neuron.py)


def _logical_cores() -> int:
    physical = 0
    for f in glob.glob("/sys/class/neuron_device/neuron*/core_count"):
        try:
            with open(f) as fh:
                physical += int(fh.read().strip())
        except (OSError, ValueError):
            pass
    return physical // int(os.environ.get("NEURON_LOGICAL_NC_CONFIG") or 2)


if "NEURON_RT_VISIBLE_CORES" not in os.environ:
    first = int((os.environ.get("STRANDS_NEURON_CORES") or "0").split("-")[0].split(",")[0])
    past = first + max(BACKEND_CORES, int(os.environ.get("STRANDS_NEURON_TP") or 0))
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(past if past < _logical_cores() else first)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """The in-process Neuron kernel tests last (stable: each group keeps its order)."""
    items.sort(
        key=lambda it: it.path.name in IN_PROCESS and it.get_closest_marker("neuron") is not None
    )


@pytest.fixture(autouse=True)
def _deterministic():
    try:
        import torch
    except ModuleNotFoundError:  # the torch-free tests (tests/test_core_*.py) run without it
        yield
        return
    torch.manual_seed(0)
    yield
