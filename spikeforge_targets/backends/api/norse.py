"""Norse neuron factories behind the isolated SDK probe.

Split out of the ``api`` package root so each vendor's runner lives in its
own file. Upstream API churn stays contained here.

The factories build the real upstream PyTorch cells,
``norse.torch.LIFCell(p=norse.torch.LIFParameters(...))`` and
``norse.torch.LICell(p=norse.torch.LIParameters(...))``, whose
parameter tuples carry *inverse* time constants
(``tau_mem_inv = 1 / tau_mem``, ``tau_syn_inv = 1 / tau_syn``), leak
and reset potentials, and (for LIF) ``v_th``. Callers pass plain
floats: the cell constructors coerce each field with
``torch.as_tensor``, exactly as upstream examples do. A missing
``norse`` package raises :class:`BackendUnavailableError`; there is
no fallback shim.
"""

from importlib import import_module
from typing import Any

from spikeforge_targets.backends.api.probes import require
from spikeforge_targets.backends.errors import BackendUnavailableError


def _norse_torch() -> Any:
    """Return the ``norse.torch`` submodule, or raise unavailable."""
    norse = require("norse", "norse")
    torch_mod = getattr(norse, "torch", None)
    if torch_mod is not None:
        return torch_mod
    try:
        return import_module("norse.torch")
    except ImportError as exc:
        raise BackendUnavailableError("norse", "norse") from exc


def norse_lif(
    tau_mem_inv: float, tau_syn_inv: float, v_leak: float,
    v_th: float, v_reset: float,
) -> Any:
    """Return a ``norse.torch.LIFCell``; taus are inverse constants."""
    nt = _norse_torch()
    params = nt.LIFParameters(
        tau_syn_inv=tau_syn_inv, tau_mem_inv=tau_mem_inv,
        v_leak=v_leak, v_th=v_th, v_reset=v_reset,
    )
    return nt.LIFCell(p=params)


def norse_li(
    tau_mem_inv: float, tau_syn_inv: float, v_leak: float
) -> Any:
    """Return a ``norse.torch.LICell`` for the given parameters."""
    nt = _norse_torch()
    params = nt.LIParameters(
        tau_syn_inv=tau_syn_inv,
        tau_mem_inv=tau_mem_inv,
        v_leak=v_leak,
    )
    return nt.LICell(p=params)
