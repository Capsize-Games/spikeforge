"""Lava backend: spec-only. No verified adapter is shipped, ever.

The previous stubbed-run tests asserted a mocked emulator/device success
path; that path never injected spikes and has been removed. These tests
pin the honest contract instead: status ``spec_only``, never available,
and compile/run (direct and through ``compile_run``) always refused.
"""

import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from spikeforge.nir_bridge import api as nir_api
from spikeforge.nir_bridge.exporter import to_nir
from spikeforge.topology.builder import build_module
from spikeforge.topology.spec import chain
from spikeforge.topology.stage import Stage
from spikeforge_targets.backends import api, backend_for, compile_run
from spikeforge_targets.backends.errors import (
    BackendUnavailableError,
    SpecOnlyBackendError,
)
from spikeforge_targets.backends.lava_backend import (
    LavaBackend,
    lower_program,
)

pytest.importorskip("nir")


@pytest.fixture
def lava(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Install a fake ``lava`` module for the duration of a test."""
    module = types.ModuleType("lava")
    module.__version__ = "0.0.test"
    monkeypatch.setitem(sys.modules, "lava", module)
    return module


def _graph() -> Any:
    """Return a dense linear/neuron chain graph."""
    spec = chain([
        Stage("fc1", "linear", {"in_features": 8, "out_features": 5}),
        Stage("lif1", "leaky", {"beta": 0.9, "reset": "zero"}),
        Stage("fc2", "linear", {"in_features": 5, "out_features": 3}),
        Stage("lif2", "leaky", {"beta": 0.9, "reset": "zero"}),
    ])
    return to_nir(spec, build_module(spec))


def _spikes() -> torch.Tensor:
    """Return a fixed-seed spike train for the chain graph."""
    torch.manual_seed(0)
    return torch.rand(6, 2, 8)


def test_lava_absent_is_spec_only_not_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the SDK the path reports spec_only, never a fake run."""
    monkeypatch.delitem(sys.modules, "lava", raising=False)
    result = compile_run("lava_loihi2", _graph(), _spikes())
    assert result.status == "spec_only"
    assert result.path is None
    assert result.readout is None
    assert any("spec-only" in note for note in result.notes)


def test_lava_present_sdk_is_still_spec_only(
    lava: types.ModuleType,
) -> None:
    """An installed-looking SDK never makes the backend available."""
    backend = backend_for("lava_loihi2")
    assert backend is not None
    assert backend.available() is False
    assert api.backend_available("lava_loihi2") is False
    result = compile_run("lava_loihi2", _graph(), _spikes())
    assert result.status == "spec_only"
    assert result.status != "ok"
    assert result.path is None


def test_lava_compile_and_run_raise_spec_only(
    lava: types.ModuleType,
) -> None:
    """Direct compile/run raise the typed spec-only error."""
    backend = LavaBackend()
    with pytest.raises(SpecOnlyBackendError):
        backend.compile(_graph(), None)
    with pytest.raises(BackendUnavailableError):
        backend.run(None, _spikes())
    with pytest.raises(SpecOnlyBackendError):
        api.lava_run({"layers": []}, _spikes(), False)


def test_lava_lowering_still_describes_the_spec() -> None:
    """Lowering describes a chain as a spec; it is not execution."""
    program = lower_program(_graph())
    kinds = [layer["kind"] for layer in program["layers"]]
    assert kinds == ["Linear", "LIF", "Linear", "LIF"]
    assert program["layers"][0]["size"] == 5


def _conv_graph() -> Any:
    """Return a linear ``Input -> Conv2d -> Output`` graph."""
    source = nir_api.node_class("Input")({"input": None})
    sink = nir_api.node_class("Output")({"output": None})
    weight = np.zeros((1, 1, 3, 3), np.float32)
    conv = nir_api.node_class("Conv2d")(
        None, weight, 1, 0, 1, 1, np.zeros(1, np.float32)
    )
    return nir_api.node_class("NIRGraph")(
        {"input": source, "conv": conv, "output": sink},
        [("input", "conv"), ("conv", "output")],
        type_check=False,
    )


def test_lava_direct_compile_rejects_before_lowering() -> None:
    """Direct compile is spec-only first, even for an unsupported node.

    This is the existing available-before-lowering precedence; the
    ``compile_run`` entry point instead reports graph-readiness errors
    first (see ``compile_run``), so malformed graphs keep their named
    error there.
    """
    with pytest.raises(SpecOnlyBackendError):
        LavaBackend().compile(_conv_graph(), None)
