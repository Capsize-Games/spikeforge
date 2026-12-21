"""Tests for in-memory ``hub_load`` and read-only-safe ``hub_inspect``."""

import asyncio
from pathlib import Path
from typing import Any, Dict, List

import pytest
from _fakes import FakeWS

from server.demo import READ_ONLY_ENV
from server.handlers import dispatch
from server.protocol_handlers import PROTOCOL_ACTIONS
from server.schemas import ClientMessage
from server.session import Session
from spikeforge.data import datasets
from spikeforge.network import model_store
from spikeforge_hub import cache

pytest.importorskip("nir")

_DATA_ROOT = Path(__file__).resolve().parent.parent / "build"


async def _dispatch(message: ClientMessage) -> List[Dict[str, Any]]:
    """Dispatch one message against a fresh session and return sent frames."""
    session = Session(asyncio.get_running_loop())
    ws = FakeWS()
    await dispatch(ws, session, message)
    return ws.sent


@pytest.fixture
def demo_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Enable read-only mode and isolate model/hub writable directories."""
    monkeypatch.setenv(READ_ONLY_ENV, "1")
    models = tmp_path / "models"
    hub_dir = tmp_path / "hub"
    models.mkdir()
    hub_dir.mkdir()
    monkeypatch.setattr(model_store, "MODEL_DIR", str(models))
    monkeypatch.setattr(cache, "HUB_CACHE_DIR", str(hub_dir))
    return tmp_path


def test_protocol_actions_include_hub_load() -> None:
    """The shared protocol router registers ``hub_load``."""
    assert "hub_load" in PROTOCOL_ACTIONS


def test_hub_load_requires_name(demo_env: Path) -> None:
    """Calling ``hub_load`` without a name returns a named error."""
    sent = asyncio.run(_dispatch(ClientMessage(type="hub_load")))
    assert [m["type"] for m in sent] == ["error"]
    assert "requires a model name" in sent[0]["payload"]


@pytest.mark.parametrize(
    ("entry_id", "expected"),
    [
        ("nope/missing", "unknown catalog entry"),
        ("nir/fc_small", "only packaged reference checkpoints"),
        ("reference/shd-conv1d-cuba", "not supported in the image viewer"),
        (
            "reference/telemetry-anomaly-delta",
            "not supported in the image viewer",
        ),
        (
            "reference/rsi-search-policy-w1",
            "not supported in the image viewer",
        ),
    ],
)
def test_hub_load_rejects_unsupported_entries(
    demo_env: Path, entry_id: str, expected: str
) -> None:
    """Unknown, bundled, and non-image checkpoints fail with clear reasons."""
    sent = asyncio.run(
        _dispatch(ClientMessage(type="hub_load", name=entry_id))
    )
    assert [m["type"] for m in sent] == ["error"]
    assert expected in sent[0]["payload"]


def test_hub_inspect_allows_local_entries_read_only(demo_env: Path) -> None:
    """Local reference and bundled entries inspect with zero disk writes."""
    for entry_id, expected_kind in [
        ("reference/mnist-conv-net", "state_dict"),
        ("nir/fc_small", "nir_graph"),
    ]:
        sent = asyncio.run(
            _dispatch(ClientMessage(type="hub_inspect", name=entry_id))
        )
        assert [m["type"] for m in sent] == ["hub_inspect"]
        assert sent[0]["payload"]["kind"] == expected_kind
    assert list((demo_env / "hub").iterdir()) == []
    assert list((demo_env / "models").iterdir()) == []


def test_hub_inspect_still_refuses_missing_read_only(demo_env: Path) -> None:
    """Missing/empty inspect requests keep the public demo refusal."""
    sent = asyncio.run(_dispatch(ClientMessage(type="hub_inspect")))
    assert [m["type"] for m in sent] == ["error"]
    assert "disabled on the public demo" in sent[0]["payload"]


def test_hub_load_reference_emits_viewer_and_inference(
    demo_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading a reference image model works under READ_ONLY without writes."""
    if not (_DATA_ROOT / "MNIST").exists():
        pytest.skip("MNIST fixture not cached under build/")
    monkeypatch.setattr(datasets, "DATA_DIR", str(_DATA_ROOT))
    sent = asyncio.run(
        _dispatch(
            ClientMessage(type="hub_load", name="reference/mnist-conv-net")
        )
    )
    types = [m["type"] for m in sent]
    assert "model_loaded" in types
    assert "inference" in types
    assert "raster" in types
    loaded = next(m["payload"] for m in sent if m["type"] == "model_loaded")
    assert loaded["name"] == "reference/mnist-conv-net"
    assert loaded["dataset"] == "mnist"
    assert loaded["accuracy"] == 97.13
    assert loaded["input_mode"] == "raw"
    infer = next(m["payload"] for m in sent if m["type"] == "inference")
    assert infer["dataset_match"] is True
    assert list((demo_env / "models").iterdir()) == []
    assert list((demo_env / "hub").iterdir()) == []
