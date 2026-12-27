"""Tests for the R1 benchmark runner (scripts/run_r1_benchmarks.py)."""

import json
from pathlib import Path
from typing import Any

import pytest
import r1_benchmark_report as report
from r1_benchmark_metrics import (
    dense_macs,
    latency_summary,
    peak_rss_mb,
    percentile,
    sop_mac_report,
    sparse_sops,
)
from run_r1_benchmarks import main


def test_percentile_interpolates() -> None:
    """Known samples give known percentiles (linear interpolation)."""
    assert percentile([0.0, 10.0], 50.0) == pytest.approx(5.0)
    assert percentile([1.0, 2.0, 3.0, 4.0], 95.0) == pytest.approx(3.85)
    assert percentile([7.0], 95.0) == pytest.approx(7.0)


def test_percentile_rejects_bad_inputs() -> None:
    """Empty samples and out-of-range percentiles raise ValueError."""
    with pytest.raises(ValueError):
        percentile([], 50.0)
    with pytest.raises(ValueError):
        percentile([1.0], 101.0)
    with pytest.raises(ValueError):
        latency_summary([])


def test_latency_summary_orders_p50_p95() -> None:
    """Synthetic samples satisfy p50 <= p95 and sane aggregates."""
    summary = latency_summary([3.0, 1.0, 2.0, 100.0])
    assert summary["p50_ms"] <= summary["p95_ms"]
    assert summary["mean_ms"] == pytest.approx(26.5)
    assert summary["count"] == 4


def test_op_counts_synthetic() -> None:
    """Dense MACs and sparse SOPs follow their stated definitions."""
    rows = [("fc1", 10, 4, 6), ("fc2", 4, 2, 3)]
    assert dense_macs(rows, steps=5, batch=2) == (40 + 8) * 10
    assert sparse_sops(rows) == 6 * 4 + 3 * 2
    ops = sop_mac_report(rows, steps=5, batch=2)
    assert ops["dense_macs"] == 480
    assert ops["sparse_sops"] == 30
    assert ops["sparse_sop_to_dense_mac_ratio"] == pytest.approx(30 / 480)


def test_op_counts_reject_bad_data() -> None:
    """Zero steps and negative counts raise instead of passing silently."""
    with pytest.raises(ValueError):
        dense_macs([("fc1", 10, 4, 6)], steps=0, batch=1)
    with pytest.raises(ValueError):
        sparse_sops([("fc1", 10, 4, -1)])
    with pytest.raises(ValueError):
        sparse_sops([("fc1", 0, 4, 6)])


def test_peak_rss_conversion() -> None:
    """Linux KiB and macOS byte conversions both land in MiB."""
    assert peak_rss_mb(2048, "linux") == pytest.approx(2.0)
    assert peak_rss_mb(2 * 1024 * 1024, "darwin") == pytest.approx(2.0)
    with pytest.raises(ValueError):
        peak_rss_mb(0, "linux")


def _load_dry_run(tmp_path: Path) -> dict[str, Any]:
    """Run a dry-run into tmp_path and return the parsed JSON."""
    assert main(["--dry-run", "--out-dir", str(tmp_path)]) == 0
    json_path = tmp_path / "r1_benchmarks.json"
    md_path = tmp_path / "r1_benchmarks.md"
    assert json_path.is_file() and md_path.is_file()
    assert "energy_measured: False" in md_path.read_text(encoding="utf-8")
    return json.loads(json_path.read_text(encoding="utf-8"))


def test_dry_run_schema(tmp_path: Path) -> None:
    """Dry-run JSON carries every required key with honest nulls."""
    payload = _load_dry_run(tmp_path)
    for key in ("schema", "schema_version", "dry_run", "warmup",
                "repeats", "energy_measured", "energy_note",
                "metric_definitions", "environment", "nir_bench",
                "configs"):
        assert key in payload
    assert payload["energy_measured"] is False
    assert payload["dry_run"] is True
    env = payload["environment"]
    assert isinstance(env["python_version"], str)
    assert env["git"]["sha"] is None or isinstance(env["git"]["sha"], str)
    assert isinstance(payload["nir_bench"]["present"], bool)
    assert payload["configs"], "expected at least one config"
    for config in payload["configs"]:
        assert isinstance(config["dense_macs"], int)
        assert config["dense_macs"] > 0
        assert config["sparse_sops"] is None
        assert config["latency"]["snntorch"] is None


def test_bad_out_dir_is_an_error(tmp_path: Path) -> None:
    """An out-dir that is an existing file fails with exit code 2."""
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    assert main(["--dry-run", "--out-dir", str(blocker)]) == 2
    with pytest.raises(NotADirectoryError):
        report.validate_out_dir(blocker)


def test_missing_nir_bench_recorded_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absent nir_bench is recorded present:false, never an error."""
    monkeypatch.setattr(report.shutil, "which", lambda name: None)
    probe = report.probe_nir_bench(tmp_path)
    assert probe["present"] is False
    assert probe["path"] is None
    assert probe["timings"] is None
