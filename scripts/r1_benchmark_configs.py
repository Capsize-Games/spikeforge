"""Reference configurations for the R1 benchmark runner.

Each config names an existing preset in
:mod:`spikeforge.topology.presets` (``fc_small``, ``fc_legacy``,
``recurrent_net``) with tiny sizes so a full pass stays fast. Spike
inputs are generated locally with a fixed seed; no dataset download
is involved, so the run is reproducible offline.
"""

from dataclasses import dataclass
from typing import Any, List, Mapping

from spikeforge.topology.presets import (
    fc_legacy,
    fc_small,
    recurrent_net,
)
from spikeforge.topology.spec import TopologySpec


@dataclass(frozen=True)
class BenchmarkConfig:
    """One reference configuration and its input spike-train shape."""

    name: str
    preset: str
    kwargs: Mapping[str, Any]
    steps: int
    batch: int
    seed: int

    @property
    def input_size(self) -> int:
        """Return the flat input feature count of this config."""
        return int(self.kwargs["input_size"])

    def spec(self) -> TopologySpec:
        """Build the preset topology spec for this config."""
        builders = {
            "fc_small": fc_small,
            "fc_legacy": fc_legacy,
            "recurrent_net": recurrent_net,
        }
        return builders[self.preset](**dict(self.kwargs))

    def summary(self) -> Mapping[str, object]:
        """Return a JSON-able description of this config."""
        return {
            "name": self.name,
            "preset": self.preset,
            "kwargs": dict(self.kwargs),
            "steps": self.steps,
            "batch": self.batch,
            "seed": self.seed,
            "input": [self.steps, self.batch, self.input_size],
        }


#: The reference configurations measured by every R1 run.
REFERENCE_CONFIGS: List[BenchmarkConfig] = [
    BenchmarkConfig(
        name="fc_small_tiny",
        preset="fc_small",
        kwargs={"hidden": 32, "input_size": 784, "num_classes": 10},
        steps=8,
        batch=4,
        seed=0,
    ),
    BenchmarkConfig(
        name="fc_small_wide",
        preset="fc_small",
        kwargs={"hidden": 128, "input_size": 784, "num_classes": 10},
        steps=8,
        batch=4,
        seed=0,
    ),
    BenchmarkConfig(
        name="fc_legacy_tiny",
        preset="fc_legacy",
        kwargs={"hidden": 64, "input_size": 784, "num_classes": 10},
        steps=8,
        batch=4,
        seed=0,
    ),
    BenchmarkConfig(
        name="recurrent_tiny",
        preset="recurrent_net",
        kwargs={"hidden": 32, "input_size": 256, "num_classes": 10},
        steps=8,
        batch=4,
        seed=0,
    ),
]


def make_spikes(config: BenchmarkConfig) -> Any:
    """Return a seeded ``[steps, batch, input_size]`` spike tensor."""
    import torch

    generator = torch.Generator().manual_seed(config.seed)
    draws = torch.rand(
        config.steps, config.batch, config.input_size,
        generator=generator,
    )
    return (draws > 0.5).to(torch.float32)
