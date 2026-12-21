#!/usr/bin/env python3
"""Export companion ``.nir.json``, ``.int8.nir.json``, and ``.energy.json``.

Reads every ``source == "reference"`` entry in ``spikeforge_hub/models.json``,
rebuilds its ``TopologySpec`` + ``StageModule`` from either its shipped preset
or its ``.manifest.json`` sidecar spec, loads the trained ``state_dict``, and
writes three companion artifacts under ``--out`` (default:
``build/reference_artifacts/``):

- ``<stem>.nir.json``       — exact version-stamped NIR graph envelope
- ``<stem>.int8.nir.json``  — per-tensor int8 quantized NIR graph envelope
- ``<stem>.energy.json``    — event-driven SOP/MAC/AC energy estimate
                              (always ``estimate: true``)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from spikeforge.nir_bridge.exporter import to_nir
from spikeforge.nir_bridge.serialization import save_graph
from spikeforge.topology.builder import build_module
from spikeforge.topology.edge import Edge
from spikeforge.topology.registry import build_topology
from spikeforge.topology.spec import TopologySpec
from spikeforge.topology.stage import Stage
from spikeforge_targets.energy.accounting import account_spikes
from spikeforge_targets.event_runtime.errors import UnsupportedKindError
from spikeforge_targets.quantize_weights import _weights

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "spikeforge_hub" / "models.json"
WEIGHTS_DIR = REPO_ROOT / "spikeforge_hub" / "weights"
DEFAULT_OUT = REPO_ROOT / "build" / "reference_artifacts"


def _spec_from_manifest(manifest: dict[str, Any]) -> TopologySpec:
    """Reconstruct a ``TopologySpec`` from a sidecar manifest dict."""
    raw = manifest["spec"]
    stages = [
        Stage(s["name"], s["kind"], dict(s.get("params", {})))
        for s in raw["stages"]
    ]
    edges = [
        Edge(e["source"], e["target"], delayed=bool(e.get("delayed", False)))
        for e in raw["edges"]
    ]
    return TopologySpec(
        stages=stages,
        edges=edges,
        input=raw["input"],
        output=raw["output"],
    )


def _rebuild_model(
    entry: dict[str, Any], weights_path: Path
) -> tuple[TopologySpec, Any, int, list[int]]:
    """Rebuild ``(spec, module, steps, input_shape)`` for one entry."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    meta = ckpt.get("meta") or {}
    stem = weights_path.stem
    sidecar = WEIGHTS_DIR / f"{stem}.manifest.json"
    if sidecar.is_file():
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        spec = _spec_from_manifest(manifest)
        module = build_module(spec)
        steps = int(manifest.get("num_steps", 12))
        raw_shape = manifest.get("input_shape")
        if raw_shape:
            shape = [int(x) for x in raw_shape]
        else:
            first_fc = next(
                s for s in spec.stages if s.kind == "linear"
            )
            shape = [int(first_fc.params["in_features"])]
    else:
        topo = str(meta.get("topology") or entry["topology"])
        params = dict(meta.get("topology_params") or {})
        for key in ("hidden", "beta", "num_classes"):
            if key in meta and key not in params:
                params[key] = meta[key]
        spec, module = build_topology(topo, params)
        steps = int(meta.get("num_steps", 25))
        if topo == "conv_net":
            in_ch = int(params.get("in_channels", 1))
            side = int(params.get("input_size", 28))
            shape = [in_ch, side, side]
        elif topo in ("fc_legacy", "recurrent_net"):
            shape = [int(params.get("input_size", 784))]
        else:
            shape = [1, 28, 28]
    module.load_state_dict(state_dict, strict=True)
    module.eval()
    return spec, module, steps, shape


def _export_one(
    entry: dict[str, Any], out_dir: Path, target: str
) -> dict[str, Any]:
    """Generate ``.nir.json``, ``.int8.nir.json``, and ``.energy.json``."""
    weights_name = str(entry["weights"])
    weights_path = WEIGHTS_DIR / weights_name
    stem = weights_path.stem
    spec, module, steps, shape = _rebuild_model(entry, weights_path)

    nir_path = out_dir / f"{stem}.nir.json"
    int8_path = out_dir / f"{stem}.int8.nir.json"
    energy_path = out_dir / f"{stem}.energy.json"

    graph = to_nir(spec, module)
    save_graph(graph, str(nir_path))

    q_graph, q_layers, q_applied, q_reason = _weights(graph, "weight_int8")
    save_graph(q_graph, str(int8_path))

    torch.manual_seed(0)
    sample = (torch.rand(min(steps, 16), 2, *shape) > 0.85).float()
    energy_dict: dict[str, Any] | None
    sop_counts: dict[str, Any] | None
    energy_reason: str | None = None
    try:
        sparse_result, energy_report = account_spikes(module, sample, target)
        energy_dict = energy_report.to_dict()
        sop_counts = dict(sparse_result.counts)
    except UnsupportedKindError as exc:
        energy_dict = None
        sop_counts = None
        energy_reason = str(exc)
    energy_payload = {
        "model_id": entry["id"],
        "weights": weights_name,
        "quantization": {
            "scheme": "weight_int8",
            "applied": q_applied,
            "reason": q_reason,
            "layers": list(q_layers),
        },
        "energy": energy_dict,
        "energy_unavailable_reason": energy_reason,
        "sample_shape": list(sample.shape),
        "sample_density": 0.15,
        "sop_counts": sop_counts,
        "estimate": True,
    }
    energy_path.write_text(
        json.dumps(energy_payload, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "id": entry["id"],
        "nir": str(nir_path.name),
        "nir_bytes": nir_path.stat().st_size,
        "int8_nir": str(int8_path.name),
        "int8_bytes": int8_path.stat().st_size,
        "energy": str(energy_path.name),
    }


def main(argv: list[str] | None = None) -> int:
    """Export companion artifacts for every reference model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target", default="lava_loihi2")
    args = parser.parse_args(argv)

    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    entries = [
        e for e in payload.get("entries", []) if e.get("source") == "reference"
    ]
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in entries:
        info = _export_one(entry, out_dir, args.target)
        results.append(info)
        print(
            f"exported {info['id']}: nir={info['nir_bytes']}B "
            f"int8={info['int8_bytes']}B"
        )
    (out_dir / "index.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
