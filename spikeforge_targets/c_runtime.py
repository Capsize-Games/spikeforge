"""Capability profile for the nir-c-runtime C deployment target.

The C runtime's loader (``KIND_TABLE`` in
``include/nir_c_runtime/graph.h``) implements 17 node kinds:
``Input``, ``Output``, ``Conv2d``, ``Conv1d``, ``Affine``,
``Linear``, ``Flatten``, ``AvgPool2d``, ``SumPool2d``, ``LI``,
``LIF``, ``IF``, ``CubaLIF``, ``Threshold``, ``Scale``, ``Delay``,
and parameterless ``ReLU``. Any other kind fails graph load with a
named error. This module owns the supported-kind set as data so it
can track the C repository's releases.

This is a profile, not a registry entry: :func:`spec` returns a
:class:`TargetSpec` that :func:`classify` accepts, so capability rows can
be produced on demand, but the target stays out of ``builtin_targets()``
because it has no executable simulator backend and every registered
target is required to have one.
"""

from typing import Dict, FrozenSet

from spikeforge_targets.target_spec import TargetSpec

#: Registry-style name used in reports and matrices.
TARGET_NAME = "nir-c-runtime"
#: nir-c-runtime commit whose ``KIND_TABLE`` this profile tracks.
#: Re-audit ``graph.h``/``graph.c``/``ops.c``/``runtime.c`` when it moves.
TRACKED_COMMIT = "d3d479b"

#: Every NIR node kind the C loader implements, in ``KIND_TABLE`` order.
#: Single-sourced: the validator and the profile doc both reference this.
SUPPORTED: FrozenSet[str] = frozenset(
    {
        "Input",
        "Output",
        "Conv2d",
        "Conv1d",
        "Affine",
        "Linear",
        "Flatten",
        "AvgPool2d",
        "SumPool2d",
        "LI",
        "LIF",
        "IF",
        "CubaLIF",
        "Threshold",
        "Scale",
        "Delay",
        "ReLU",
    }
)

#: Kinds outside the profile with a spikeforge-side workaround, for
#: messages. Empty while the C loader covers every kind spikeforge
#: emits; kept so :mod:`spikeforge_targets.c_runtime_shapes` has one
#: place to look up a hint when a future kind is dropped upstream.
KNOWN_GAPS: Dict[str, str] = {}


def spec() -> TargetSpec:
    """Return the ``nir-c-runtime`` target spec for capability checks."""
    return TargetSpec(
        name=TARGET_NAME,
        kind="hardware",
        description=(
            "nir-c-runtime C loader for embedded targets; validated "
            "pure-Python against its declared node-kind profile."
        ),
        extra="nir-c-runtime",
        supported=SUPPORTED,
        constraints={
            "dtype": "float32",
            "timestep_ms": 1.0,
            "quantization": "none",
            "activation_quantization": "none",
        },
    )
