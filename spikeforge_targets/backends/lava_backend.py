"""The Lava / Loihi 2 backend: declared spec, no shipped execution.

``lava_loihi2`` is spec-only. The catalog declares the primitives it
would run, but no verified live Lava execution adapter is shipped yet,
so this backend never reports available and compile/run always raise
:class:`SpecOnlyBackendError` -- even when a ``lava`` package is
installed. The shared lowering can still describe a chain as a spec;
lowering is not execution and is never reported as a run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from spikeforge_targets.backends import lowering
from spikeforge_targets.backends.errors import (
    STATUS_SPEC_ONLY,
    SpecOnlyBackendError,
)

if TYPE_CHECKING:
    from spikeforge_targets.backends.result import BackendResult


def lower_program(graph: Any) -> dict[str, Any]:
    """Lower a linear graph to a layer program (spec description only)."""
    return lowering.linear_program(graph)


class LavaBackend:
    """A spec-only backend: compile and run always raise the named error."""

    name = "lava_loihi2"
    #: Execution status: spec-only, never executable.
    execution_status = STATUS_SPEC_ONLY

    def available(self) -> bool:
        """Return False always: no verified Lava adapter is shipped."""
        return False

    def compile(self, graph: Any, spec: Any) -> Any:
        """Refuse to compile: the Lava backend is spec-only."""
        raise SpecOnlyBackendError(self.name, "lava")

    def run(self, compiled: Any, spikes: Any) -> BackendResult:
        """Refuse to run: the Lava backend is spec-only."""
        raise SpecOnlyBackendError(self.name, "lava")
