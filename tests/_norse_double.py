"""Real-signature Norse test double shared by the backend tests.

Mimics the upstream PyTorch API surface the adapter uses:
``norse.torch.LIFParameters``/``LIParameters`` parameter tuples and
``LIFCell(p=...)``/``LICell(p=...)`` cells called as
``cell(x, state) -> (out, state)``. Dynamics follow the reference
zero-order-hold recurrence (one step at ``dt = 1``), so wiring
errors (wrong gain, wrong fields, dropped state) show up as parity
drift against the reference interpreter.
"""

import sys
import types
from math import exp
from typing import Any, NamedTuple, Optional

import torch


class LIFParameters(NamedTuple):
    """Mirror of ``norse.torch.LIFParameters`` fields."""

    tau_syn_inv: float = 200.0
    tau_mem_inv: float = 100.0
    v_leak: float = 0.0
    v_th: float = 1.0
    v_reset: float = 0.0
    method: str = "super"
    alpha: float = 100.0


class LIParameters(NamedTuple):
    """Mirror of ``norse.torch.LIParameters`` fields."""

    tau_syn_inv: float = 200.0
    tau_mem_inv: float = 100.0
    v_leak: float = 0.0


class LIFState(NamedTuple):
    """Mirror of ``norse.torch.LIFState`` ``(z, v, i)``."""

    z: Any
    v: Any
    i: Any


class LIState(NamedTuple):
    """Mirror of ``norse.torch.LIState`` ``(v,)``."""

    v: Any


def _mem(prev: Any, x: Any, params: Any) -> Any:
    """Return one zero-order-hold membrane step at ``dt = 1``."""
    decay = exp(-float(params.tau_mem_inv))
    leak = float(params.v_leak)
    return leak + (prev - leak) * decay + x


_DEFAULT_LIF = LIFParameters()
_DEFAULT_LI = LIParameters()


class FakeLIFCell:
    """Stand-in ``norse.torch.LIFCell(p=...)``."""

    def __init__(self, p: LIFParameters = _DEFAULT_LIF) -> None:
        """Store the parameters exactly as the real cell does."""
        self.p = p

    def __call__(self, x: Any, state: Optional[LIFState] = None) -> Any:
        """Return the (spike, state) pair for one step."""
        prev = torch.zeros_like(x) if state is None else state.v
        mem = _mem(prev, x, self.p)
        spike = (mem > float(self.p.v_th)).to(x.dtype)
        reset = torch.as_tensor(
            float(self.p.v_reset), dtype=x.dtype, device=x.device
        )
        stored = torch.where(spike > 0, reset, mem)
        return spike, LIFState(z=spike, v=stored, i=x)


class FakeLICell:
    """Stand-in ``norse.torch.LICell(p=...)``."""

    def __init__(self, p: LIParameters = _DEFAULT_LI) -> None:
        """Store the parameters exactly as the real cell does."""
        self.p = p

    def __call__(self, x: Any, state: Optional[LIState] = None) -> Any:
        """Return the (membrane, state) pair for one step."""
        prev = torch.zeros_like(x) if state is None else state.v
        mem = _mem(prev, x, self.p)
        return mem, LIState(v=mem)


def install_norse_double(monkeypatch: Any) -> types.ModuleType:
    """Install the double as ``norse``/``norse.torch`` in sys.modules."""
    sub = types.ModuleType("norse.torch")
    sub.LIFParameters, sub.LIParameters = LIFParameters, LIParameters
    sub.LIFCell, sub.LICell = FakeLIFCell, FakeLICell
    module = types.ModuleType("norse")
    module.torch, module.__version__ = sub, "0.0.test"
    monkeypatch.setitem(sys.modules, "norse", module)
    monkeypatch.setitem(sys.modules, "norse.torch", sub)
    return module
