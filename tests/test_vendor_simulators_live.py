"""Live simulator verification for Speck (Sinabs) and Xylo (Rockpool).

Each test is gated by ``pytest.importorskip`` so environments without optional
vendor SDKs skip honestly while CI/dev environments with ``sinabs`` or
``rockpool`` verify real end-to-end execution, batch state preservation, and
numerical parity against the reference interpreter.
"""

from typing import Any

import pytest
import torch

from spikeforge.nir_bridge.exporter import to_nir
from spikeforge.topology.builder import build_module
from spikeforge.topology.spec import chain
from spikeforge.topology.stage import Stage
from spikeforge_targets.backends import compile_run


def _graph() -> Any:
    """Return a bias-free linear LIF chain supported by Speck and Xylo."""
    spec = chain([
        Stage(
            "fc1",
            "linear",
            {"in_features": 6, "out_features": 5, "bias": False},
        ),
        Stage("lif1", "leaky", {"beta": 0.9, "reset": "zero"}),
        Stage(
            "fc2",
            "linear",
            {"in_features": 5, "out_features": 3, "bias": False},
        ),
        Stage("lif2", "leaky", {"beta": 0.9, "reset": "zero"}),
    ])
    torch.manual_seed(7)
    return to_nir(spec, build_module(spec))


def _spikes() -> torch.Tensor:
    """Return a deterministic multi-batch spike train ``[T, B, F]``."""
    torch.manual_seed(3)
    return (torch.rand(12, 4, 6) > 0.35).float()


def test_speck_sinabs_live_matches_reference() -> None:
    """Sinabs ``LIF`` matches hard-zero-reset reference LIF on a batch."""
    pytest.importorskip("sinabs")
    pytest.importorskip("nir")
    graph = _graph()
    spikes = _spikes()
    ref = compile_run("reference", graph, spikes)
    speck = compile_run("speck", graph, spikes)
    assert speck.status == "ok"
    assert speck.path == "speck_simulator"
    assert speck.estimate is True
    assert speck.readout is not None
    assert ref.readout is not None
    assert speck.readout.shape == ref.readout.shape == (4, 3)
    max_diff = (speck.readout - ref.readout).abs().max().item()
    assert max_diff < 1e-5, f"speck drifted from reference by {max_diff}"


def test_xylo_rockpool_live_executes_batch() -> None:
    """Rockpool ``LIFNeuronTorch`` runs end to end with batch > 1."""
    pytest.importorskip("rockpool")
    pytest.importorskip("nir")
    graph = _graph()
    spikes = _spikes()
    xylo = compile_run("xylo", graph, spikes)
    assert xylo.status == "ok"
    assert xylo.path == "xylo_simulator"
    assert xylo.estimate is True
    assert xylo.readout is not None
    assert xylo.readout.shape == (4, 3)
    assert torch.isfinite(xylo.readout).all()
