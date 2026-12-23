"""Shared test setup.

Keeps the suite quiet and deterministic: the Hub's progress bars and warnings
otherwise bury the actual test output, and an unseeded torch makes every test that
draws random tensors produce different numbers run to run.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# The Neuron tests that open a NeuronCore in the pytest process itself (the kernel tests in
# tests/test_neuron_attn.py and tests/test_neuron_moe_routed.py open neuron:0) take the first
# core of STRANDS_NEURON_CORES, the cores the backend tests use, rather than whichever core the
# runtime picks. Without it, on an instance where another process holds a core, they fail with
# "cores busy". Set before torch-neuronx is imported (the runtime reads it once).
if "NEURON_RT_VISIBLE_CORES" not in os.environ and (
    cores := os.environ.get("STRANDS_NEURON_CORES")
):
    os.environ["NEURON_RT_VISIBLE_CORES"] = cores.split("-")[0].split(",")[0]


@pytest.fixture(autouse=True)
def _deterministic():
    try:
        import torch
    except ModuleNotFoundError:  # the torch-free tests (tests/test_core_*.py) run without it
        yield
        return
    torch.manual_seed(0)
    yield
