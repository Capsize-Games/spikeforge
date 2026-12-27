"""Pure metric helpers for the R1 benchmark runner.

Definitions (counted from actually executed graphs, never estimated
from a stand-in model):

* **Dense MACs** -- for every ``linear`` stage of the executed
  ``TopologySpec``, ``in_features * out_features`` multiply-accumulates
  per sample per time step. Bias adds are excluded. Totals multiply by
  ``steps * batch`` for the measured run.
* **Sparse SOPs** -- spike-driven operations the same run *would* need
  if each linear layer accumulated only on nonzero input activations:
  for each linear stage, ``(nonzero entries of its actual input spike
  tensor over the run) * out_features``. This is an equivalent-op
  count derived from the executed spike trains, not a hardware op
  count: the dense kernels that actually ran still did dense work.
* **Ratio** -- ``sparse_sops / dense_macs`` over the same run.
"""

from typing import Mapping, Sequence, Tuple

#: One linear stage's contribution: (stage, in_f, out_f, nonzero_in).
LinearCount = Tuple[str, int, int, int]


def percentile(samples: Sequence[float], pct: float) -> float:
    """Return the ``pct`` percentile with linear interpolation.

    The rank is ``pct / 100 * (n - 1)`` over the sorted samples,
    matching the common ``linear`` convention. Empty samples or a
    percentile outside ``[0, 100]`` raise ``ValueError``.
    """
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"percentile out of range: {pct}")
    if not samples:
        raise ValueError("percentile of empty samples is undefined")
    ordered = sorted(float(item) for item in samples)
    rank = pct / 100.0 * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    span = ordered[high] - ordered[low]
    return ordered[low] + frac * span


def latency_summary(samples_ms: Sequence[float]) -> Mapping[str, float]:
    """Return p50/p95/mean latency stats in milliseconds."""
    if not samples_ms:
        raise ValueError("latency summary needs at least one sample")
    values = [float(item) for item in samples_ms]
    return {
        "p50_ms": percentile(values, 50.0),
        "p95_ms": percentile(values, 95.0),
        "mean_ms": sum(values) / len(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "count": len(values),
    }


def dense_macs(
    linears: Sequence[LinearCount], steps: int, batch: int
) -> int:
    """Return total dense MACs for ``steps`` x ``batch`` executions."""
    if steps <= 0 or batch <= 0:
        raise ValueError("steps and batch must be positive")
    per_run = sum(in_f * out_f for _, in_f, out_f, _ in linears)
    return per_run * steps * batch


def sparse_sops(linears: Sequence[LinearCount]) -> int:
    """Return spike-driven SOPs from actual nonzero input counts."""
    total = 0
    for stage, in_f, out_f, nonzero in linears:
        if in_f <= 0 or out_f <= 0 or nonzero < 0:
            raise ValueError(f"bad op count for stage {stage!r}")
        total += nonzero * out_f
    return total


def sop_mac_report(
    linears: Sequence[LinearCount], steps: int, batch: int
) -> Mapping[str, object]:
    """Return dense MACs, sparse SOPs, and their ratio for one run."""
    macs = dense_macs(linears, steps, batch)
    sops = sparse_sops(linears)
    detail = [
        {
            "stage": stage,
            "in_features": in_f,
            "out_features": out_f,
            "nonzero_inputs": nonzero,
            "dense_macs_total": in_f * out_f * steps * batch,
            "sparse_sops_total": nonzero * out_f,
        }
        for stage, in_f, out_f, nonzero in linears
    ]
    return {
        "dense_macs": macs,
        "sparse_sops": sops,
        "sparse_sop_to_dense_mac_ratio": (sops / macs) if macs else None,
        "per_stage": detail,
    }


def peak_rss_mb(maxrss_raw: int, platform: str) -> float:
    """Convert a ``ru_maxrss`` value to MiB for the host platform.

    Linux reports KiB; macOS reports bytes. Negative or zero raw
    values raise ``ValueError`` rather than silently reporting junk.
    """
    if maxrss_raw <= 0:
        raise ValueError(f"invalid ru_maxrss value: {maxrss_raw}")
    if platform == "darwin":
        return maxrss_raw / (1024.0 * 1024.0)
    return maxrss_raw / 1024.0


def rss_unit(platform: str) -> str:
    """Return the unit ``ru_maxrss`` is reported in on ``platform``."""
    return "bytes" if platform == "darwin" else "KiB"
