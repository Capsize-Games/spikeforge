"""Node checks for the kinds added after the original 11-kind profile.

``Linear``, ``Conv1d``, ``LIF``, ``IF``, ``CubaLIF`` and ``ReLU``
joined the C loader's ``KIND_TABLE`` (see
:mod:`spikeforge_targets.c_runtime`); their parameter shapes mirror
the ``nir_linear_params_t``/``nir_conv1d_params_t``/
``nir_lif_params_t``/``nir_if_params_t``/``nir_cuba_params_t``
structs in ``graph.h``. Split out of ``c_runtime_shapes`` so that
module stays within the project file-length limit; the shared
summary-shape primitives live there and are imported here. A
``None`` reason means the node conforms.
"""

import math
from typing import Any, Mapping, Optional, Sequence, Tuple

from spikeforge_targets.c_runtime_shapes import (
    _array_shape,
    _as_float,
    _is_int,
    _is_number,
)

#: Optional LIF reset modes the C loader accepts (``graph.h``):
#: hard reset stores ``v_reset``; subtractive reset keeps the
#: residual above threshold. JSON summaries spell them as strings;
#: the binary form spells them 0/1.
RESET_MODES = ("hard", "subtractive", 0, 1)


def _scalar_int(value: Any) -> Optional[int]:
    """Return ``value`` as an int, accepting a singleton list too."""
    if _is_int(value):
        return int(value)
    if isinstance(value, list) and len(value) == 1 and _is_int(value[0]):
        return int(value[0])
    return None


def _numbers_reason(
    kind: str, params: Mapping[str, Any], keys: Sequence[str]
) -> Optional[str]:
    """Return why any of ``keys`` is missing or non-numeric, if any."""
    for key in keys:
        if not _is_number(params.get(key)):
            return f"{kind} {key} must be a number"
    return None


def _taus_reason(
    kind: str, params: Mapping[str, Any], keys: Sequence[str]
) -> Optional[str]:
    """Return why any of ``keys`` is not a finite positive tau."""
    for key in keys:
        tau = _as_float(params.get(key))
        if tau is None or not math.isfinite(tau):
            return f"{kind} {key} must be a finite number"
        if tau <= 0.0:
            return f"{kind} {key} must be positive; the C op rejects <= 0"
    return None


def _reset_mode_reason(params: Mapping[str, Any]) -> Optional[str]:
    """Return why an optional LIF ``reset_mode`` breaks the C loader."""
    if "reset_mode" not in params:
        return None
    mode = params.get("reset_mode")
    if isinstance(mode, bool) or mode not in RESET_MODES:
        return "LIF reset_mode must be 'hard' or 'subtractive'"
    return None


def _neuron_reason(
    kind: str,
    params: Mapping[str, Any],
    taus: Sequence[str],
    numbers: Sequence[str],
) -> Optional[str]:
    """Return why a neuron node's params break the C op, if any."""
    return (
        _taus_reason(kind, params, taus)
        or _numbers_reason(kind, params, numbers)
        or _reset_mode_reason(params)
    )


def _linear_reason(params: Mapping[str, Any]) -> Optional[str]:
    """Return why a Linear node's params break the C loader, if any."""
    if _array_shape(params.get("weight"), 2) is None:
        return "Linear weight must be a 2D [out, in] float array"
    return None


def _conv1d_weight_reason(params: Mapping[str, Any]) -> Optional[str]:
    """Return why a Conv1d weight or bias breaks the C loader."""
    shape = _array_shape(params.get("weight"), 3)
    if shape is None:
        return "Conv1d weight must be a 3D [out, in, k] float array"
    bias = params.get("bias")
    if bias is None:
        return None
    bias_shape = _array_shape(bias, 1)
    if bias_shape is None or bias_shape[0] != shape[0]:
        return "Conv1d bias must be null or a 1D array of out_channels"
    return None


def _grid_int(
    params: Mapping[str, Any], key: str, minimum: int
) -> Tuple[Optional[int], Optional[str]]:
    """Return a Conv1d grid int and its rejection reason, if any."""
    value = _scalar_int(params.get(key))
    if value is None or value < minimum:
        return None, f"Conv1d {key} must be an int >= {minimum}"
    return value, None


def _conv1d_grid_reason(params: Mapping[str, Any]) -> Optional[str]:
    """Return why a Conv1d grid breaks the C convolution, if any."""
    for key, minimum in (("stride", 1), ("padding", 0), ("dilation", 1)):
        _, reason = _grid_int(params, key, minimum)
        if reason is not None:
            return reason
    groups = _scalar_int(params.get("groups"))
    if groups != 1:
        return "Conv1d groups must be 1; the C convolution is dense-only"
    return None


def _conv1d_reason(params: Mapping[str, Any]) -> Optional[str]:
    """Return why a Conv1d node's params break the C loader, if any."""
    return _conv1d_weight_reason(params) or _conv1d_grid_reason(params)


def kind_reason(kind: str, params: Mapping[str, Any]) -> Optional[str]:
    """Return why a later-added kind's params break the C loader."""
    if kind == "Linear":
        return _linear_reason(params)
    if kind == "Conv1d":
        return _conv1d_reason(params)
    if kind == "LIF":
        return _neuron_reason(
            kind, params, ("tau",), ("r", "v_leak", "v_threshold", "v_reset")
        )
    if kind == "IF":
        return _neuron_reason(
            kind, params, (), ("r", "v_threshold", "v_reset")
        )
    if kind == "CubaLIF":
        nums = ("r", "v_leak", "v_threshold", "v_reset", "w_in")
        return _neuron_reason(kind, params, ("tau_syn", "tau_mem"), nums)
    return None
