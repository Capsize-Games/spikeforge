"""Vendor-simulator runners behind the isolated SDK probe.

Split out of the ``api`` package root so each vendor's runner lives in its
own file. Speck, Xylo, and SpiNNaker2 share one stepping loop over a lowered
dense/neuron chain; each runner names its simulator path so a result is never
read as an on-chip measurement.
"""

import math
from importlib import import_module
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from spikeforge_targets.backends.api.probes import require
from spikeforge_targets.backends.errors import BackendUnavailableError

#: Node kinds a lowered program expresses as a neuron layer.
NEURON_KINDS = ("LIF", "LI")


def _tau_from_decay(decay: float) -> float:
    """Invert ``decay = 1 - exp(-1 / tau)`` back to ``tau`` safely."""
    beta = min(max(1.0 - float(decay), 1e-6), 1.0 - 1e-7)
    return -1.0 / math.log(beta)


def _weighted(weight: Any, value: Any) -> Any:
    """Apply one dense layer's weight matrix to a step's activations."""
    matrix = torch.as_tensor(
        np.asarray(weight), dtype=value.dtype, device=value.device
    )
    return value @ matrix.t()


def _neuron_step(neuron: Any, value: Any, state: Any) -> Tuple[Any, Any]:
    """Return the ``(output, state)`` pair for one vendor neuron step."""
    result = neuron(value) if state is None else neuron(value, state)
    if isinstance(result, tuple):
        return result[0], result[1]
    return result, result


def _neurons(program: Dict[str, Any], cls: Any) -> List[Any]:
    """Build one neuron per neuron layer and ``None`` for dense layers."""
    return [
        cls(**dict(layer["params"]))
        if layer["kind"] in NEURON_KINDS
        else None
        for layer in program["layers"]
    ]


def _run_step(
    program: Dict[str, Any], value: Any, neurons: List[Any],
    states: Dict[int, Any],
) -> Any:
    """Step one input ``value`` through every layer of ``program``."""
    for position, layer in enumerate(program["layers"]):
        if layer["kind"] in NEURON_KINDS:
            value, states[position] = _neuron_step(
                neurons[position], value, states.get(position)
            )
        else:
            value = _weighted(layer["params"]["weight"], value)
    return value


def _run_program(
    program: Dict[str, Any], spikes: Any, neurons: List[Any]
) -> Any:
    """Step a lowered program through ``neurons`` and return the readout.

    The readout follows the reference/Norse convention: the value reaching the
    output node averaged over the run, so a vendor trajectory compares directly
    against the reference interpreter's.
    """
    steps = int(spikes.shape[0])
    states: Dict[int, Any] = {}
    total = None
    for index in range(steps):
        stepped = _run_step(program, spikes[index], neurons, states)
        total = stepped if total is None else total + stepped
    readout = total / steps if total is not None else spikes.new_zeros(0)
    return np.asarray(readout.detach().cpu())


def _neuron_class(
    module: Any, name: str, candidates: Sequence[str]
) -> Any:
    """Return the first available neuron class, or raise a named reason."""
    holders = (
        module,
        getattr(module, "layers", None),
        getattr(module, "nn", None),
        getattr(module, "snn", None),
    )
    for holder in holders:
        if holder is None:
            continue
        for attr in candidates:
            cls = getattr(holder, attr, None)
            if cls is not None:
                return cls
    raise BackendUnavailableError(
        name, f"installed SDK exposes none of {', '.join(candidates)}"
    )


def _vendor_readout(
    program: Dict[str, Any], spikes: Any, cls: Any, path: str
) -> Dict[str, Any]:
    """Run a lowered program through a vendor neuron class; name the path."""
    return {
        "readout": _run_program(program, spikes, _neurons(program, cls)),
        "path": path,
    }


def _sinabs_layer(
    sinabs: Any, layer: Dict[str, Any], dtype: Any, device: Any
) -> Any:
    """Build one ``sinabs.layers.LIF`` matching hard-zero-reset NIR LIF."""
    activation = import_module("sinabs.activation")
    tau = _tau_from_decay(layer["params"]["decay"])
    thr = (
        float("inf")
        if layer["kind"] == "LI"
        else float(layer["params"]["v_threshold"])
    )
    lif = sinabs.layers.LIF(
        tau_mem=tau,
        spike_threshold=torch.tensor(thr, dtype=dtype, device=device),
        spike_fn=activation.SingleSpike,
        reset_fn=activation.MembraneReset(),
        norm_input=False,
    )
    lif.eval()
    return lif


def sinabs_run(program: Dict[str, Any], spikes: Any) -> Dict[str, Any]:
    """Execute a lowered linear program on the Sinabs / Speck simulator.

    Verified against ``sinabs==3.1.3``: ``sinabs.layers.LIF`` consumes
    ``[batch, time, features]`` sequences and uses ``SingleSpike`` plus
    ``MembraneReset`` with ``norm_input=False``, matching hard-zero-reset
    reference LIF dynamics. The returned path names the simulator, never a
    probed chip.
    """
    sinabs = require("sinabs", "speck")
    value = spikes.transpose(0, 1)
    with torch.no_grad():
        for layer in program["layers"]:
            if layer["kind"] in NEURON_KINDS:
                lif = _sinabs_layer(sinabs, layer, value.dtype, value.device)
                value = lif(value)
            else:
                value = _weighted(layer["params"]["weight"], value)
    readout = value.mean(dim=1)
    return {
        "readout": np.asarray(readout.detach().cpu()),
        "path": "speck_simulator",
    }


def _rockpool_neuron_cls() -> Any:
    """Import Rockpool's ``LIFNeuronTorch`` or raise a named error."""
    try:
        mod = import_module("rockpool.nn.modules.torch")
    except ImportError as exc:
        raise BackendUnavailableError(
            "xylo", "rockpool[torch] is required for LIFNeuronTorch"
        ) from exc
    cls = getattr(mod, "LIFNeuronTorch", None)
    if cls is None:
        raise BackendUnavailableError(
            "xylo", "installed rockpool exposes no LIFNeuronTorch"
        )
    return cls


def rockpool_run(program: Dict[str, Any], spikes: Any) -> Dict[str, Any]:
    """Execute a lowered linear program on the Rockpool / Xylo simulator.

    Verified against ``rockpool==3.1.0``: ``LIFNeuronTorch`` consumes the full
    ``[batch, time, features]`` tensor in one call (preserving per-item batch
    state) and applies subtractive reset. The path names the simulator so a
    result is never read as an on-chip measurement.
    """
    require("rockpool", "xylo")
    cls = _rockpool_neuron_cls()
    value = spikes.transpose(0, 1)
    with torch.no_grad():
        for layer in program["layers"]:
            if layer["kind"] in NEURON_KINDS:
                size = int(layer["size"])
                tau = _tau_from_decay(layer["params"]["decay"])
                thr = (
                    float("inf")
                    if layer["kind"] == "LI"
                    else float(layer["params"]["v_threshold"])
                )
                lif = cls(
                    shape=(size,),
                    tau_mem=torch.full(
                        (size,), tau, dtype=value.dtype, device=value.device
                    ),
                    threshold=torch.full(
                        (size,), thr, dtype=value.dtype, device=value.device
                    ),
                    dt=1.0,
                )
                lif.reset_state()
                result = lif(value)
                value = result[0] if isinstance(result, tuple) else result
            else:
                value = _weighted(layer["params"]["weight"], value)
    readout = value.mean(dim=1)
    return {
        "readout": np.asarray(readout.detach().cpu()),
        "path": "xylo_simulator",
    }


def spinnaker2_run(program: Dict[str, Any], spikes: Any) -> Dict[str, Any]:
    """Execute a lowered linear program on the SpiNNaker2 host simulator.

    SpiNNaker2's software simulator runs the lowered chain in process; the path
    names the host simulator so a result is never read as a board measurement.
    """
    spinnaker2 = require("spinnaker2", "spinnaker2")
    cls = _neuron_class(
        spinnaker2, "spinnaker2", ("LIF", "SpikingNeuron", "Neuron")
    )
    return _vendor_readout(program, spikes, cls, "spinnaker2_simulator")
