"""Convert canonical NIR neuron parameters into ``nir`` kwargs.

The canonical contract uses ``tau_mem``/``R``; ``nir.LIF`` and ``nir.LI``
spell those ``tau``/``r``, so the rename lives here. Every value is a
scalar ``float32`` array because the NIR neuron nodes require all their
parameters to share a shape.

``nir.CubaLIF`` scales its input spike by ``w_in`` before integrating the
synaptic current. With zero-order hold the synaptic input gain is
``w_in * (1 - exp(-dt / tau_syn))``, so ``w_in = 1 / (1 - alpha)`` makes it
exactly one and matches snnTorch's ``syn = alpha * syn + input``.
"""

import inspect
from math import exp
from typing import Any, Dict, Mapping

import numpy as np

from spikeforge.nir_bridge import api


def _scalar(value: Any) -> np.ndarray:
    """Return ``value`` as a scalar float32 array."""
    return np.array(float(value), dtype=np.float32)


def _accepts_kwarg(node_name: str, kwarg: str) -> bool:
    """Return True when the installed ``nir.<node_name>`` accepts ``kwarg``.

    ``sinabs==3.1.3`` pins ``nir<=1.0.4``, whose ``LIF``/``CubaLIF`` do not
    accept ``v_reset``; ``nir>=1.0.8`` does. Checking once lets graphs export
    cleanly on both releases.
    """
    cls = api.node_class(node_name)
    if cls is None:
        return True
    try:
        return kwarg in inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return True


def lif_kwargs(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``nir.LIF`` keyword arguments for canonical ``params``."""
    kwargs: Dict[str, Any] = {
        "tau": _scalar(params["tau_mem"]),
        "r": _scalar(params["R"]),
        "v_leak": _scalar(params["v_leak"]),
        "v_threshold": _scalar(params["v_threshold"]),
    }
    if _accepts_kwarg("LIF", "v_reset"):
        kwargs["v_reset"] = _scalar(params["v_reset"])
    return kwargs


def li_kwargs(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``nir.LI`` keyword arguments for canonical ``params``."""
    return {
        "tau": _scalar(params["tau_mem"]),
        "r": _scalar(params["R"]),
        "v_leak": _scalar(params["v_leak"]),
    }


def cuba_kwargs(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``nir.CubaLIF`` keyword arguments for canonical ``params``."""
    tau_syn = float(params["tau_syn"])
    dt = float(params.get("dt", 1.0))
    decay = exp(-dt / tau_syn)
    kwargs: Dict[str, Any] = {
        "tau_syn": _scalar(tau_syn),
        "tau_mem": _scalar(params["tau_mem"]),
        "r": _scalar(params["R"]),
        "v_leak": _scalar(params["v_leak"]),
        "v_threshold": _scalar(params["v_threshold"]),
        "w_in": _scalar(1.0 / (1.0 - decay)),
    }
    if _accepts_kwarg("CubaLIF", "v_reset"):
        kwargs["v_reset"] = _scalar(params["v_reset"])
    return kwargs
