"""Reproducible R1 benchmark runner for spikeforge backends.

Measures wall latency, peak RSS, sparse-SOP vs dense-MAC op counts,
and NIR-reference drift across the reference configurations in
:mod:`r1_benchmark_configs`. The snnTorch side executes through the
simulator's single temporal loop (``simulator.runner.run`` on a
``build_module`` rendering); the reference side executes the
exported NIR graph (``to_nir``) through the independent
``NirInterpreter``. Op counts come from the executed ``TopologySpec``
linear stages and actual spike tensors (see ``r1_benchmark_metrics``).
No hardware energy measurement is performed (``energy_measured:
false``); a found ``nir_bench`` binary is recorded, never timed.

Usage: python scripts/run_r1_benchmarks.py [--dry-run]
    [--repeats N] [--warmup N] [--out-dir PATH]
"""

import argparse
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from r1_benchmark_bootstrap import REPO_ROOT
from r1_benchmark_configs import (
    REFERENCE_CONFIGS,
    BenchmarkConfig,
    make_spikes,
)
from r1_benchmark_metrics import (
    LinearCount,
    dense_macs,
    latency_summary,
    peak_rss_mb,
    rss_unit,
    sop_mac_report,
)
from r1_benchmark_report import (
    ENERGY_NOTE,
    METRIC_DEFINITIONS,
    SCHEMA,
    SCHEMA_VERSION,
    environment_facts,
    probe_nir_bench,
    validate_out_dir,
    write_reports,
)

ExecFn = Callable[[], Any]


def _resolve_input(
    spec: Any, traj_spikes: Mapping[str, Any], spikes: Any, name: str
) -> Optional[Any]:
    """Return the executed tensor feeding linear stage ``name``."""
    for edge in spec.inbound(name):
        source = edge.source
        if source in traj_spikes:
            return traj_spikes[source]
        if source == spec.input:
            return spikes
        stage = spec.stage(source)
        if stage.kind == "flatten":
            return spikes
    return None


def collect_linears(
    spec: Any, traj_spikes: Mapping[str, Any], spikes: Any = None
) -> List[LinearCount]:
    """Collect (stage, in, out, nonzero) per linear stage.

    With ``spikes=None`` (dry-run) nonzero counts are zero: shapes
    only, so dense MACs are exact but SOPs stay unmeasured.
    """
    rows: List[LinearCount] = []
    for stage in spec.stages:
        if stage.kind != "linear":
            continue
        tensor = _resolve_input(spec, traj_spikes, spikes, stage.name)
        nonzero = int((tensor != 0).sum().item()) if tensor is not None else 0
        rows.append((stage.name, int(stage.params["in_features"]),
                     int(stage.params["out_features"]), nonzero))
    return rows


def time_runs(fn: ExecFn, warmup: int, repeats: int) -> List[float]:
    """Return per-run wall times in ms, warmup runs excluded."""
    for _ in range(warmup):
        fn()
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def peak_rss() -> Dict[str, Any]:
    """Return current process peak RSS converted to MiB."""
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "peak_rss_mb": peak_rss_mb(raw, sys.platform),
        "ru_maxrss_raw": raw,
        "ru_maxrss_unit": rss_unit(sys.platform),
    }


def _drift(interp_result: Any, traj: Any) -> Dict[str, Any]:
    """Return readout drift and spike agreement vs the reference."""
    from spikeforge.nir_bridge.drift import compare

    metrics = compare(interp_result.readout, traj.logits)
    agreements: List[float] = []
    for name, ref in interp_result.spikes.items():
        got = traj.spikes.get(name)
        if got is not None and got.shape == ref.shape:
            agreements.append(float((got == ref).float().mean().item()))
    mean_agree = sum(agreements) / len(agreements) if agreements else None
    return {
        "readout_max_abs": metrics["max_abs"],
        "readout_mean_abs": metrics["mean_abs"],
        "spike_agreement_mean": mean_agree,
    }


def benchmark_config(config: BenchmarkConfig, warmup: int,
                     repeats: int) -> Dict[str, Any]:
    """Measure one config on both backends and return its record."""
    import torch

    from spikeforge.simulator.runner import run as simulate
    from spikeforge.topology.builder import build_module

    torch.manual_seed(config.seed)
    spec = config.spec()
    module = build_module(spec)
    module.eval()
    spikes = make_spikes(config)

    def snntorch_run() -> Any:
        with torch.no_grad():
            return simulate(module, spikes, track=True)

    traj = snntorch_run()
    snn_samples = time_runs(snntorch_run, warmup, repeats)
    record: Dict[str, Any] = dict(config.summary())
    record["warmup"] = warmup
    record["repeats"] = repeats
    record["latency"] = {"snntorch": latency_summary(snn_samples)}
    record["nir_reference_error"] = None
    _benchmark_nir(spec, module, spikes, warmup, repeats, record, traj)
    linears = collect_linears(spec, traj.spikes, spikes)
    record.update(sop_mac_report(linears, config.steps, config.batch))
    record.update(peak_rss())
    return record


def _benchmark_nir(spec: Any, module: Any, spikes: Any, warmup: int,
                 repeats: int, record: Dict[str, Any], traj: Any) -> None:
    """Time the NIR reference interpreter and compute drift."""
    try:
        from spikeforge.nir_bridge.exporter import to_nir
        from spikeforge.nir_bridge.interpreter import NirInterpreter

        graph = to_nir(spec, module)
        interpreter = NirInterpreter(graph)
    except Exception as err:  # recorded, never fabricated
        record["latency"]["nir_reference"] = None
        record["drift"] = None
        record["nir_reference_error"] = f"{type(err).__name__}: {err}"
        return
    result = interpreter.run(spikes)
    samples = time_runs(lambda: interpreter.run(spikes), warmup, repeats)
    record["latency"]["nir_reference"] = latency_summary(samples)
    record["drift"] = _drift(result, traj)


def dry_config(config: BenchmarkConfig) -> Dict[str, Any]:
    """Return a timing-free record with shape-derived dense MACs."""
    record: Dict[str, Any] = dict(config.summary())
    record.update({
        "latency": {"snntorch": None, "nir_reference": None},
        "drift": None, "nir_reference_error": None,
        "dense_macs": dense_macs(
            collect_linears(config.spec(), {}),
            config.steps, config.batch),
        "sparse_sops": None, "sparse_sop_to_dense_mac_ratio": None,
        "peak_rss_mb": None,
    })
    return record


def build_payload(configs: List[BenchmarkConfig], warmup: int,
                repeats: int, dry_run: bool,
                repo_root: Path) -> Dict[str, Any]:
    """Assemble the full report payload for one benchmark pass."""
    make = dry_config if dry_run else (
        lambda cfg: benchmark_config(cfg, warmup, repeats))
    records = [make(config) for config in configs]
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "dry_run": dry_run,
        "warmup": warmup,
        "repeats": repeats,
        "energy_measured": False,
        "energy_note": ENERGY_NOTE,
        "metric_definitions": METRIC_DEFINITIONS,
        "environment": environment_facts(repo_root),
        "nir_bench": probe_nir_bench(repo_root),
        "configs": records,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the benchmark runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--out-dir",
                        default=str(REPO_ROOT / "build" / "r1_benchmarks"))
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmup < 0:
        parser.error("--repeats must be >= 1 and --warmup >= 0")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    """Run the benchmarks and write JSON plus Markdown reports."""
    args = parse_args(argv)
    try:
        out_dir = validate_out_dir(Path(args.out_dir))
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    payload = build_payload(list(REFERENCE_CONFIGS), args.warmup,
                            args.repeats, args.dry_run, REPO_ROOT)
    paths = write_reports(out_dir, payload)
    print(f"wrote {paths['json']}")
    print(f"wrote {paths['md']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
