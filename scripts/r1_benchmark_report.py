"""Environment facts and report writers for the R1 benchmarks."""

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

SCHEMA = "spikeforge.r1_benchmarks"
SCHEMA_VERSION = 1
ENERGY_NOTE = (
    "No hardware joule measurement is performed by this runner; "
    "energy_measured is false and no energy figures are reported."
)
METRIC_DEFINITIONS = {
    "latency": (
        "Wall-clock milliseconds per full run() over the config's "
        "spike train, warmup iterations excluded; counts recorded."
    ),
    "peak_rss": (
        "Process peak RSS from resource.getrusage(RUSAGE_SELF) "
        "ru_maxrss after the config's runs (monotonic process peak, "
        "not a per-config delta)."
    ),
    "dense_macs": (
        "Sum over executed linear stages of in_features*out_features "
        "per sample per step, times steps*batch. Bias adds excluded."
    ),
    "sparse_sops": (
        "Sum over executed linear stages of (nonzero entries in the "
        "stage's actual input spike tensor over the run) * "
        "out_features. Equivalent spike-driven ops from the executed "
        "spike trains; the dense kernels that ran still did dense "
        "work, so this is not a hardware op count."
    ),
    "drift": (
        "Max abs difference between NirInterpreter readout and the "
        "snnTorch simulator logits on identical seeded inputs."
    ),
}


def git_commit(repo_root: Path) -> Dict[str, Optional[str]]:
    """Return the HEAD commit SHA, or a null SHA with a note."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root), capture_output=True, text=True,
            timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError) as err:
        return {"sha": None, "note": f"git unavailable: {err}"}
    sha = proc.stdout.strip()
    return {"sha": sha or None, "note": None if sha else "empty SHA"}


def torch_facts() -> Dict[str, Any]:
    """Return torch version and CUDA facts, or nulls if absent."""
    try:
        import torch
    except ImportError:
        return {"version": None, "cuda_available": None,
                "cuda_device": None}
    device = None
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        device = torch.cuda.get_device_name(0)
    return {
        "version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": device,
    }


def probe_nir_bench(repo_root: Path) -> Dict[str, Any]:
    """Probe for a nir_bench binary; absence is recorded, not fatal.

    The binary is never executed: this runner defines no invocation
    contract for it, so it fabricates no timings for it.
    """
    found = shutil.which("nir_bench")
    if not found:
        build = repo_root / "build"
        if build.is_dir():
            for candidate in sorted(build.rglob("nir_bench*")):
                if candidate.is_file():
                    found = str(candidate)
                    break
    return {
        "present": found is not None,
        "path": found,
        "timings": None,
        "note": (
            "nir_bench probed only; no timings measured for it."
            if found else "nir_bench not found on PATH or under "
            "build/; recorded absent, not fatal."
        ),
    }


def environment_facts(repo_root: Path) -> Dict[str, Any]:
    """Assemble version, git, and hardware facts for the report."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "machine": platform.machine(),
        "torch": torch_facts(),
        "git": git_commit(repo_root),
    }


def validate_out_dir(out_dir: Path) -> Path:
    """Return ``out_dir`` created, or raise a clear error."""
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(
            f"out-dir exists and is not a directory: {out_dir}"
        )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        raise OSError(f"cannot create out-dir {out_dir}: {err}") from err
    return out_dir


def write_reports(
    out_dir: Path, payload: Mapping[str, Any]
) -> Dict[str, Path]:
    """Write the JSON and Markdown reports, returning their paths."""
    validate_out_dir(out_dir)
    json_path = out_dir / "r1_benchmarks.json"
    md_path = out_dir / "r1_benchmarks.md"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def _fmt(value: Any) -> str:
    """Format one report cell without inventing missing values."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _config_lines(config: Mapping[str, Any]) -> str:
    """Render one config's result lines for the Markdown report."""
    lines = [f"### {config['name']} ({config['preset']})", ""]
    lines.append(f"- input [T,B,F]: `{config['input']}`")
    lines.append(f"- dense MACs: {_fmt(config.get('dense_macs'))}")
    lines.append(f"- sparse SOPs: {_fmt(config.get('sparse_sops'))}")
    ratio = config.get("sparse_sop_to_dense_mac_ratio")
    lines.append(f"- sparse SOP / dense MAC: {_fmt(ratio)}")
    lines.append(f"- peak RSS MiB: {_fmt(config.get('peak_rss_mb'))}")
    drift = config.get("drift") or {}
    lines.append(
        f"- drift max abs: {_fmt(drift.get('readout_max_abs'))}"
    )
    for backend in ("snntorch", "nir_reference"):
        lat = (config.get("latency") or {}).get(backend)
        if lat:
            lines.append(
                f"- {backend} latency ms p50={_fmt(lat['p50_ms'])} "
                f"p95={_fmt(lat['p95_ms'])} mean={_fmt(lat['mean_ms'])}"
            )
        else:
            lines.append(f"- {backend} latency: n/a")
    lines.append("")
    return "\n".join(lines)


def render_markdown(payload: Mapping[str, Any]) -> str:
    """Render the full Markdown report from a payload dict."""
    env = payload["environment"]
    lines = [
        "# R1 benchmark results",
        "",
        f"- schema: `{payload['schema']}` v{payload['schema_version']}",
        f"- git commit: {_fmt(env['git']['sha'])}",
        f"- python: {env['python_version']}",
        f"- torch: {_fmt(env['torch']['version'])}",
        f"- machine: {env['machine']} ({_fmt(env['processor'])})",
        f"- energy_measured: {payload['energy_measured']}",
        f"- {payload['energy_note']}",
        f"- dry_run: {payload['dry_run']}",
        "",
        "Metric definitions are recorded in the JSON payload under "
        "`metric_definitions`.",
        "",
    ]
    for config in payload["configs"]:
        lines.append(_config_lines(config))
    return "\n".join(lines)
