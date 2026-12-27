"""Norse backend: honest absence, real-signature cells, refused graphs."""

import sys
import types
from typing import Any

import pytest
import torch
from _norse_double import LIFState, LIState, install_norse_double

from spikeforge.nir_bridge.exporter import to_nir
from spikeforge.topology import presets
from spikeforge.topology.builder import build_module
from spikeforge.topology.spec import chain
from spikeforge.topology.stage import Stage
from spikeforge_targets.backends import api, compile_run
from spikeforge_targets.backends.errors import BackendUnavailableError
from spikeforge_targets.backends.norse_backend import NorseBackend


@pytest.fixture
def norse(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Install a real-signature ``norse.torch`` double module."""
    return install_norse_double(monkeypatch)


def _graph() -> Any:
    """Return a norse-representable zero-reset linear chain graph."""
    pytest.importorskip("nir")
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


def test_norse_absent_raises_backend_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Factories and compile raise the typed error when norse is absent."""
    monkeypatch.setitem(sys.modules, "norse", None)
    monkeypatch.setitem(sys.modules, "norse.torch", None)
    with pytest.raises(BackendUnavailableError):
        api.norse_lif(0.1, 0.1, 0.0, 1.0, 0.0)
    with pytest.raises(BackendUnavailableError):
        NorseBackend().compile(object(), None)


def test_norse_absent_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the SDK compile_run reports unavailable, never raises."""
    monkeypatch.setattr(api, "module_available", lambda name: False)
    result = compile_run("norse", _graph(), _spikes())
    assert result.status == "unavailable"
    assert result.notes and result.readout is None
    assert result.rewritten is not None


def test_norse_available_flag_follows_the_sdk(
    norse: types.ModuleType,
) -> None:
    """The backend advertises availability exactly when the SDK imports."""
    assert NorseBackend().available() is True


def test_factories_build_cells_with_mapped_params(
    norse: types.ModuleType,
) -> None:
    """``norse_lif``/``norse_li`` build cells whose parameters round-trip."""
    lif = api.norse_lif(0.1, 0.2, 0.05, 1.5, 0.25)
    assert (lif.p.tau_mem_inv, lif.p.tau_syn_inv) == (0.1, 0.2)
    assert (lif.p.v_leak, lif.p.v_th, lif.p.v_reset) == (0.05, 1.5, 0.25)
    li = api.norse_li(0.25, 0.5, -0.1)
    assert (li.p.tau_mem_inv, li.p.tau_syn_inv, li.p.v_leak) == (
        0.25, 0.5, -0.1
    )


def test_cells_return_out_state_tuples_and_thread_state(
    norse: types.ModuleType,
) -> None:
    """Cells return ``(out, state)`` and thread state across steps."""
    lif = api.norse_lif(0.1, 0.1, 0.0, 1.0, 0.0)
    out, state = lif(torch.zeros(3), None)
    assert isinstance(state, LIFState) and out.shape == (3,)
    _, state = lif(torch.zeros(3), state)
    assert isinstance(state, LIFState)
    li = api.norse_li(0.1, 0.1, 0.0)
    mem, li_state = li(torch.ones(3), None)
    assert isinstance(li_state, LIState)
    mem2, _ = li(torch.ones(3), li_state)
    assert float(mem2[0]) > float(mem[0])


def _node_init(self: Any, **fields: Any) -> None:
    """Store ``fields`` as attributes on a fake NIR node instance."""
    self.__dict__.update(fields)


def _node_class(name: str) -> Any:
    """Return a fake NIR node class (backend reads kind from its name)."""
    return type(name, (), {"__init__": _node_init})


def _fake_graph(neuron: Any) -> Any:
    """Return a one-neuron linear fake graph around ``neuron``."""
    nodes = {"input": _node_class("Input")(), "n1": neuron,
             "output": _node_class("Output")()}
    edges = [("input", "n1"), ("n1", "output")]
    return types.SimpleNamespace(nodes=nodes, edges=edges)


def _params(neuron: Any) -> Any:
    """Return the compiled cell parameters for a one-neuron fake graph."""
    return NorseBackend().compile(_fake_graph(neuron), None)["layers"][1][2].p


def test_backend_maps_node_params(norse: types.ModuleType) -> None:
    """NIR tau/threshold/reset/leak map to Norse inverse-tau fields."""
    lif = _node_class("LIF")(
        tau=10.0, r=2.0, v_leak=0.1, v_threshold=1.5, v_reset=0.25
    )
    p = _params(lif)
    assert p.tau_mem_inv == pytest.approx(0.1)
    assert p.tau_syn_inv == pytest.approx(0.1)
    assert (p.v_leak, p.v_th, p.v_reset) == pytest.approx((0.1, 1.5, 0.25))
    li = _node_class("LI")(tau=4.0, r=1.0, v_leak=-0.2)
    p = _params(li)
    assert p.tau_mem_inv == pytest.approx(0.25)
    assert p.tau_syn_inv == pytest.approx(0.25)
    assert p.v_leak == pytest.approx(-0.2)


def test_backend_defaults_missing_reset(norse: types.ModuleType) -> None:
    """A LIF node with ``v_reset=None`` maps to Norse ``v_reset=0.0``."""
    node = _node_class("LIF")(
        tau=4.0, r=1.0, v_leak=0.0, v_threshold=1.0, v_reset=None
    )
    assert _params(node).v_reset == 0.0


def test_norse_run_matches_the_reference(norse: types.ModuleType) -> None:
    """A stubbed Norse run compiles, executes, and compares cleanly."""
    result = compile_run("norse", _graph(), _spikes())
    assert result.status == "ok" and result.ok() is True
    assert sorted(result.spikes) == ["lif1", "lif2"]
    assert result.compare is not None
    assert result.compare["readout"]["max_abs"] <= 1e-6
    assert result.rewritten is not None


def test_norse_refuses_a_graph_with_an_unsupported_node(
    norse: types.ModuleType,
) -> None:
    """A Delay node (subtract reset) is refused with a named reason."""
    pytest.importorskip("nir")
    graph = to_nir(presets.conv_net(
        in_channels=1, channels=2, num_classes=3, input_size=8
    ))
    result = compile_run("norse", graph, torch.rand(4, 2, 1, 8, 8))
    assert result.status == "error"
    assert any("Delay" in note for note in result.notes)
    assert result.compare is None


def test_real_norse_runs_when_installed() -> None:
    """Exercise the real SDK when present; skip honestly when absent."""
    pytest.importorskip("norse")
    result = compile_run("norse", _graph(), _spikes())
    assert result.status == "ok"
    assert sorted(result.spikes) == ["lif1", "lif2"]
