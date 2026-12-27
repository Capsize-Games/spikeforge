"""Execute a target-ready graph on a vendor SNN simulator.

Speck (Sinabs) and Xylo (Rockpool) expose software simulators through
separate SDKs and follow the same backend protocol as Norse: availability
comes from the isolated probe in
:mod:`spikeforge_targets.backends.api`, the graph is lowered with the
shared linear lowering (which preserves ``Affine`` biases; see
:mod:`spikeforge_targets.backends.lowering`), and the run is delegated to
an isolated SDK touch-point that names the simulator path. A missing SDK
yields ``unavailable`` with a named reason.

SpiNNaker2 is spec-only: a target spec is declared, but no verified live
SDK execution adapter is shipped yet -- the previous runner invented a
cell API that does not exist and has been removed. Its backend never
reports available and compile/run raise ``SpecOnlyBackendError``.

No path claims a device measurement: every vendor result sets ``estimate:
true`` and names its simulator, so a Speck/Xylo run is never read as an
on-chip or on-board measurement.
"""

from typing import Any, Dict, Mapping, Optional

import torch

from spikeforge_targets.backends import api, lowering
from spikeforge_targets.backends.errors import (
    STATUS_EXECUTABLE,
    STATUS_SPEC_ONLY,
    BackendUnavailableError,
    SpecOnlyBackendError,
)
from spikeforge_targets.backends.result import (
    STATUS_OK,
    BackendResult,
)

#: Note attached to every Speck run.
SPECK_NOTE = (
    "ran on the Sinabs Speck software simulator; no chip was probed"
)
#: Note attached to every Xylo run.
XYLO_NOTE = (
    "ran on the Rockpool Xylo software simulator; no chip was probed"
)
#: The isolated SDK touch-point signature: ``(program, spikes) -> mapping``.
RunAttr = str


class VendorBackend:
    """Compile and run a linear NIR chain on one vendor backend.

    The SDK touch-point is looked up on :mod:`spikeforge_targets.backends.api`
    at run time (by attribute name), so an isolated stub, and the honest
    absence handling in that module, apply without rebinding the backend.
    A spec-only instance has no touch-point and always raises.
    """

    def __init__(
        self,
        name: str,
        extra: str,
        run_attr: Optional[RunAttr],
        path: str,
        note: str,
        execution_status: str = STATUS_EXECUTABLE,
    ) -> None:
        """Record the target name, SDK touch-point, and execution status."""
        self.name = name
        self.extra = extra
        self._run_attr = run_attr
        self._path = path
        self._note = note
        self.execution_status = execution_status

    def _spec_only(self) -> bool:
        """Return True when this backend is spec-only."""
        return self.execution_status == STATUS_SPEC_ONLY

    def available(self) -> bool:
        """Return True when the SDK imports and meets its capability check."""
        if self._spec_only():
            return False
        return api.backend_available(self.name)

    def compile(self, graph: Any, spec: Any) -> Any:
        """Lower ``graph`` to a linear program, or raise a named reason."""
        if self._spec_only():
            raise SpecOnlyBackendError(self.name, self.extra)
        if not self.available():
            raise BackendUnavailableError(self.name, self.extra)
        return lowering.linear_program(graph, target=self.name)

    def run(self, compiled: Any, spikes: Any) -> BackendResult:
        """Execute ``compiled`` on the vendor simulator and name the path."""
        if self._spec_only() or self._run_attr is None:
            raise SpecOnlyBackendError(self.name, self.extra)
        run_fn = getattr(api, self._run_attr)
        raw: Mapping[str, Any] = run_fn(compiled, spikes)
        readout = torch.as_tensor(
            raw["readout"], dtype=spikes.dtype, device=spikes.device
        )
        return BackendResult(
            target=self.name,
            status=STATUS_OK,
            steps=int(spikes.size(0)),
            readout=readout,
            notes=(self._note,),
            path=str(raw.get("path", self._path)),
            estimate=True,
        )


def vendor_backends() -> Dict[str, VendorBackend]:
    """Return the vendor backends keyed by target name."""
    return {
        "speck": VendorBackend(
            "speck", "speck", "sinabs_run", "speck_simulator", SPECK_NOTE
        ),
        "xylo": VendorBackend(
            "xylo", "xylo", "rockpool_run", "xylo_simulator", XYLO_NOTE
        ),
        "spinnaker2": VendorBackend(
            "spinnaker2",
            "spinnaker2",
            None,
            "spec_only",
            "",
            execution_status=STATUS_SPEC_ONLY,
        ),
    }
