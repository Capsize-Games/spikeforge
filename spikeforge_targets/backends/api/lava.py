"""The Lava touch-point behind the isolated SDK probe: spec-only.

No verified live Lava execution adapter is shipped yet. The previous
runner never injected spikes into its first layer, connected layers on
ports the Lava processes do not expose, and cast the monitor's dict of
traces to an array as if it were a readout, so it has been removed rather
than kept as a mocked success path. :func:`lava_run` now raises the
spec-only error and imports no Lava module at all.
"""

from typing import Any, Dict

from spikeforge_targets.backends.errors import SpecOnlyBackendError


def lava_run(
    program: Dict[str, Any], spikes: Any, device: bool
) -> Dict[str, Any]:
    """Refuse execution: the Lava backend is spec-only.

    Always raises :class:`SpecOnlyBackendError`, for every program and
    spike train.
    """
    raise SpecOnlyBackendError("lava_loihi2", "lava")
