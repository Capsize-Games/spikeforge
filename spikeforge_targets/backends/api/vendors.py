"""Vendor-simulator runners behind the isolated SDK probe.

Split out of the ``api`` package root so each vendor's runner lives in its
own file. Speck (Sinabs) and Xylo (Rockpool) execute a lowered dense/neuron
chain; each runner names its simulator path so a result is never read as an
on-chip measurement. SpiNNaker2 is spec-only (see
:mod:`spikeforge_targets.backends.vendor_backend`): its previous runner
invented a cell API that does not exist and has been removed.
"""

import math
from importlib import import_module
from typing import Any, Dict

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


def _weighted(weight: Any, value: Any, bias: Any = None) -> Any:
    """Apply one dense layer, adding its lowered bias when present.

    The bias carried by :func:`lowering.linear_program` for an ``Affine``
    node is applied here, never dropped; ``None`` means a bias-free
    ``Linear`` node.
    """
    matrix = torch.as_tensor(
        np.asarray(weight), dtype=value.dtype, device=value.device
    )
    out = value @ matrix.t()
    if bias is None:
        return out
    offset = torch.as_tensor(
        np.asarray(bias), dtype=value.dtype, device=value.device
    )
    return out + offset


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
                value = _weighted(
                    layer["params"]["weight"],
                    value,
                    layer["params"].get("bias"),
                )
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
                value = _weighted(
                    layer["params"]["weight"],
                    value,
                    layer["params"].get("bias"),
                )
    readout = value.mean(dim=1)
    return {
        "readout": np.asarray(readout.detach().cpu()),
        "path": "xylo_simulator",
    }
