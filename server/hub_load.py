"""In-memory inspection and loading of packaged hub reference checkpoints.

Both helpers operate strictly in memory with zero writes to model storage or
the hub cache, so they are safe to expose on the public ``READ_ONLY=1`` demo:

- :func:`inspect_readonly` verifies SHA-256 and loads ``reference`` checkpoints
  with ``weights_only=True``, and renders ``bundled`` NIR presets in memory.
- :func:`load_hub_reference` mounts an image-preset ``reference`` checkpoint
  onto ``session.training`` and immediately emits viewer + inference payloads.
"""

import asyncio
from typing import Any, Dict, Optional, Tuple

import torch
from fastapi import WebSocket

from server.demo import read_only
from server.engine_factory import build_encoder, ensure_dataset
from server.messages import (
    send_activity,
    send_inference,
    send_initial,
    send_locked,
)
from server.payloads import model_loaded_payload
from server.schemas import EncodeConfig, TrainConfig
from server.session import Session
from spikeforge.data.datasets import dataset_modality, dataset_names
from spikeforge_hub.artifact_report import (
    NIR_GRAPH,
    ArtifactReport,
    normalize_nodes,
)
from spikeforge_hub.catalog import get
from spikeforge_hub.entry import HubEntry
from spikeforge_hub.errors import HubArtifactError
from spikeforge_hub.inspect import inspect_artifact, reference_path


def is_loadable_image_reference(entry: HubEntry) -> bool:
    """Return True for packaged image checkpoints supported by the viewer."""
    return (
        entry.source == "reference"
        and entry.dataset is not None
        and entry.dataset in dataset_names()
        and dataset_modality(entry.dataset) == "image"
    )


def _inspect_bundled_memory(entry: HubEntry) -> Dict[str, Any]:
    """Render a bundled preset's NIR graph summary without writing to disk."""
    if not entry.topology:
        raise HubArtifactError(entry.id, "bundled entry declares no topology")
    from spikeforge.nir_bridge import graph_summary, to_nir
    from spikeforge.topology.registry import build_topology

    try:
        spec, module = build_topology(entry.topology)
        summary = graph_summary(to_nir(spec, module))
    except (ValueError, OSError, RuntimeError) as exc:
        raise HubArtifactError(
            entry.id, f"cannot render preset: {exc}"
        ) from exc
    nodes = normalize_nodes(summary["nodes"])
    edges = tuple(
        {
            "source": str(edge["source"]),
            "target": str(edge["target"]),
            "delayed": bool(edge["delayed"]),
        }
        for edge in summary["edges"]
    )
    note = f"NIR graph with {len(nodes)} nodes and {len(edges)} edges"
    return ArtifactReport(
        NIR_GRAPH, f"bundled:{entry.id}", nodes, (), edges, (note,)
    ).to_dict()


def inspect_readonly(entry_id: str) -> Optional[Dict[str, Any]]:
    """Inspect a local reference or bundled entry without writing to disk.

    Returns ``None`` for missing or remote entries so the caller can keep the
    standard read-only refusal error on them.
    """
    entry = get(entry_id)
    if entry is None:
        return None
    if entry.source == "reference":
        return inspect_artifact(reference_path(entry)).to_dict()
    if entry.source == "bundled":
        return _inspect_bundled_memory(entry)
    return None


def _load_reference_checkpoint(
    entry_id: str,
) -> Tuple[HubEntry, Dict[str, Any]]:
    """Validate, verify SHA-256, and load a packaged image checkpoint."""
    entry = get(entry_id)
    if entry is None:
        raise HubArtifactError(entry_id, "unknown catalog entry")
    if entry.source != "reference":
        raise HubArtifactError(
            entry.id, "only packaged reference checkpoints can load directly"
        )
    if not is_loadable_image_reference(entry):
        raise HubArtifactError(
            entry.id,
            f"dataset {entry.dataset!r} is not supported in the image viewer; "
            "use inspect instead",
        )
    path = reference_path(entry)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not isinstance(
        ckpt.get("state_dict"), dict
    ):
        raise HubArtifactError(entry.id, "checkpoint lacks a valid state_dict")
    return entry, ckpt


def _encode_for(entry: HubEntry, meta: Dict[str, Any]) -> EncodeConfig:
    """Build the viewer encode config matching a reference checkpoint.

    ``gain=1.0`` preserves pixel intensity scale so rate-coded spikes match
    the ``[0, 1]`` range the reference models were trained on.
    """
    return EncodeConfig(
        dataset=str(entry.dataset),
        coding="rate",
        num_steps=int(meta.get("num_steps", 25)),
        sample_index=0,
        gain=1.0,
    )


async def _emit_inference(ws: WebSocket, session: Session) -> None:
    """Run live inference on the active sample and push prediction/rasters."""
    if session.engine is None or session.training.engine is None:
        return
    result = session.training.infer(
        session.engine.spike_input(), session.engine.sample_label()
    )
    if result is None:
        return
    result["dataset_match"] = True
    await send_inference(ws, session, result)
    await send_activity(ws, session, result)


async def load_hub_reference(
    ws: WebSocket, session: Session, entry_id: str, cfg: TrainConfig
) -> None:
    """Mount a packaged reference checkpoint in memory and run inference."""
    entry, ckpt = _load_reference_checkpoint(entry_id)
    meta = dict(ckpt.get("meta") or {})
    encode = _encode_for(entry, meta)
    await session.cancel()
    session.set_config(encode)
    if not await ensure_dataset(ws, session, encode.dataset):
        return
    loop = asyncio.get_running_loop()
    engine = await loop.run_in_executor(
        None, session.training.adopt_checkpoint, ckpt, cfg, encode,
        not read_only(),
    )
    accuracy = (
        float(entry.test_accuracy)
        if entry.test_accuracy is not None
        else await loop.run_in_executor(None, engine.evaluate)
    )
    payload = model_loaded_payload(engine, entry.id, encode, accuracy)
    payload["meta"] = meta
    payload["history"] = list(ckpt.get("history", []))
    if not await build_encoder(ws, session, encode):
        return
    await send_initial(ws, session, encode)
    await send_locked(
        ws, session, {"type": "model_loaded", "payload": payload}
    )
    await _emit_inference(ws, session)
