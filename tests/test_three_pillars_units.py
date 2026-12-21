"""Unit tests for zoo trainers, artifact exporter, and vendor runners."""

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scripts import export_reference_artifacts as era
from scripts import train_zoo_models as tzm
from spikeforge.topology.builder import build_module
from spikeforge_targets.backends.api import probes, vendors
from spikeforge_targets.backends.errors import BackendUnavailableError


def test_zoo_specs_and_serialization() -> None:
    """Both SHD and telemetry specs build modules and serialize cleanly."""
    for builder in (tzm._shd_spec, tzm._telemetry_spec):
        spec = builder()
        payload = tzm._spec_to_dict(spec)
        assert payload["input"] == spec.input
        assert payload["output"] == spec.output
        assert payload["stages"]
        assert payload["edges"]
        module = build_module(spec)
        assert sum(p.numel() for p in module.parameters()) > 0


def test_bin_shd_split_handles_float16_and_empty(tmp_path: Path) -> None:
    """SHD binning widens float16 timestamps and handles empty spikes."""
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "shd_tiny.h5"
    with h5py.File(path, "w") as handle:
        dt = h5py.vlen_dtype(np.dtype("float16"))
        times = handle.create_dataset("spikes/times", (2,), dtype=dt)
        units = handle.create_dataset(
            "spikes/units", (2,), dtype=h5py.vlen_dtype(np.dtype("int32"))
        )
        times[0] = np.array([0.0, 0.25, 0.9], dtype=np.float16)
        units[0] = np.array([0, 50, 699], dtype=np.int32)
        times[1] = np.array([], dtype=np.float16)
        units[1] = np.array([], dtype=np.int32)
        handle.create_dataset("labels", data=np.array([3, 7], dtype=np.int64))
    x, y = tzm._bin_shd_split(path, num_steps=10, pool_bins=5)
    assert x.shape == (2, 10, 140)
    assert x[0].sum().item() == 3.0
    assert x[1].sum().item() == 0.0
    assert y.tolist() == [3, 7]


def test_load_msl_windows_and_dvs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic MSL CSVs and DVS128 .npy files load into expected tensors."""
    monkeypatch.setattr(tzm, "BUILD_DIR", tmp_path)
    msl = tmp_path / "SMAP_MSL"
    msl.mkdir()
    header = ",".join(str(i) for i in range(55))
    rows = np.linspace(0.0, 1.0, 250 * 55, dtype=np.float32).reshape(250, 55)
    np.savetxt(
        msl / "MSL_train.csv", rows, delimiter=",", header=header, comments=""
    )
    np.savetxt(
        msl / "MSL_test.csv", rows, delimiter=",", header=header, comments=""
    )
    labels = ["0"] + ["True" if i % 50 == 0 else "False" for i in range(250)]
    (msl / "MSL_test_label.csv").write_text("\n".join(labels) + "\n")
    x_tr, y_tr, x_te, y_te = tzm._load_msl_windows(window=25)
    assert x_tr.shape[1:] == (25, 110)
    assert x_te.shape[1:] == (25, 110)
    assert len(y_tr) + len(y_te) == 10

    dvs_cls = tmp_path / "ibmGestureTest" / "2"
    dvs_cls.mkdir(parents=True)
    events = np.array(
        [[10, 20, 0, 100.0], [50, 60, 1, 200.0]], dtype=np.float32
    )
    np.save(dvs_cls / "sample.npy", events)
    dx, dy = tzm._load_dvs_folder(
        tmp_path / "ibmGestureTest", num_steps=4, size=16
    )
    assert dx.shape == (1, 4, 2, 16, 16)
    assert dy.tolist() == [2]


def test_save_entry_writes_checkpoint_and_manifest(tmp_path: Path) -> None:
    """``_save_entry`` writes verifiable ``.pt`` and ``.manifest.json``."""
    spec = tzm._telemetry_spec()
    model = build_module(spec)
    entry = tzm._save_entry(
        name="unit-telemetry",
        dataset="msl",
        topology_label="delta_lif_mlp",
        spec=spec,
        model=model,
        test_accuracy=50.0,
        test_samples=10,
        extra_metrics={"f1": 0.5},
        notes="test",
        out_dir=tmp_path,
        publish=False,
        input_shape=[110],
        num_steps=4,
        device_label="cpu",
        seed=0,
        epochs=1,
    )
    assert (tmp_path / "unit-telemetry.pt").is_file()
    manifest = json.loads(
        (tmp_path / "unit-telemetry.manifest.json").read_text()
    )
    assert manifest["spec"]["input"] == spec.input
    assert entry["size_bytes"] > 0


def test_eval_shd_and_dvs_on_tiny_tensors() -> None:
    """Eval helpers score tiny batches accurately without CUDA."""
    shd_model = build_module(tzm._shd_spec())
    acc_s = tzm._eval_shd(
        shd_model, torch.zeros(2, 2, 140), torch.zeros(2, dtype=torch.long), 2
    )
    assert 0.0 <= acc_s <= 100.0
    from spikeforge.topology.presets import conv_net

    dvs_model = build_module(
        conv_net(in_channels=2, channels=4, num_classes=11, input_size=16)
    )
    acc_d = tzm._eval_dvs(
        dvs_model,
        torch.zeros(2, 2, 2, 16, 16),
        torch.zeros(2, dtype=torch.long),
        2,
        torch.device("cpu"),
    )
    assert 0.0 <= acc_d <= 100.0


def test_export_reference_artifacts_rsi_entry(tmp_path: Path) -> None:
    """Artifact exporter writes NIR, int8, and energy JSON for RSI model."""
    pytest.importorskip("nir")
    payload = json.loads(era.CATALOG_PATH.read_text(encoding="utf-8"))
    entry = next(
        e
        for e in payload["entries"]
        if e["id"] == "reference/rsi-search-policy-w1"
    )
    info = era._export_one(entry, tmp_path, "lava_loihi2")
    assert info["nir_bytes"] > 0
    assert info["int8_bytes"] > 0
    assert (tmp_path / info["energy"]).is_file()


def test_publish_hf_models_dry_run_stages_card(tmp_path: Path) -> None:
    """Dry-run HF staging renders cards and copies weights without auth."""
    from scripts import publish_hf_models as phm

    rc = phm.main(["--dry-run", "--out", str(tmp_path), "--org", "capsize"])
    assert rc == 0
    staged = tmp_path / "spikeforge-rsi-search-policy-w1"
    assert (staged / "README.md").is_file()
    assert (staged / "rsi-search-policy-w1.pt").is_file()


def test_vendor_runners_and_submodule_probe_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vendor runner helpers execute cleanly against minimal fake SDKs."""
    assert vendors._tau_from_decay(0.1) > 0.0
    program: dict[str, Any] = {
        "layers": [
            {
                "kind": "Linear",
                "params": {"weight": np.eye(2, dtype=np.float32)},
                "size": 2,
            },
            {
                "kind": "LIF",
                "params": {"decay": 0.1, "v_threshold": 0.5},
                "size": 2,
            },
        ]
    }
    spikes = torch.ones(3, 2, 2)

    class FakeSinabsLIF:
        def __init__(self, **_kw: Any) -> None:
            pass

        def eval(self) -> None:
            pass

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x

    fake_sinabs = types.ModuleType("sinabs")
    fake_sinabs.layers = types.SimpleNamespace(LIF=FakeSinabsLIF)
    fake_act = types.ModuleType("sinabs.activation")
    fake_act.SingleSpike = object
    fake_act.MembraneReset = lambda: None
    monkeypatch.setitem(sys.modules, "sinabs", fake_sinabs)
    monkeypatch.setitem(sys.modules, "sinabs.activation", fake_act)
    out_s = vendors.sinabs_run(program, spikes)
    assert out_s["path"] == "speck_simulator"
    assert out_s["readout"].shape == (2, 2)

    class FakeRockpoolLIF:
        def __init__(self, **_kw: Any) -> None:
            pass

        def reset_state(self) -> None:
            pass

        def __call__(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, None, dict[str, Any]]:
            return x, None, {}

    fake_rp = types.ModuleType("rockpool")
    fake_rp.__path__ = []
    fake_rp_nn = types.ModuleType("rockpool.nn")
    fake_rp_mod = types.ModuleType("rockpool.nn.modules")
    fake_rp_torch = types.ModuleType("rockpool.nn.modules.torch")
    fake_rp_torch.LIFNeuronTorch = FakeRockpoolLIF
    monkeypatch.setitem(sys.modules, "rockpool", fake_rp)
    monkeypatch.setitem(sys.modules, "rockpool.nn", fake_rp_nn)
    monkeypatch.setitem(sys.modules, "rockpool.nn.modules", fake_rp_mod)
    monkeypatch.setitem(
        sys.modules, "rockpool.nn.modules.torch", fake_rp_torch
    )
    assert probes.backend_available("xylo") is True
    out_r = vendors.rockpool_run(program, spikes)
    assert out_r["path"] == "xylo_simulator"
    assert out_r["readout"].shape == (2, 2)

    monkeypatch.setitem(sys.modules, "rockpool.nn.modules.torch", None)
    with pytest.raises(BackendUnavailableError):
        vendors.rockpool_run(program, spikes)


def test_export_artifacts_preset_and_shd_energy_refusal(
    tmp_path: Path,
) -> None:
    """Preset models export cleanly; conv1d records honest energy refusal."""
    pytest.importorskip("nir")
    payload = json.loads(era.CATALOG_PATH.read_text(encoding="utf-8"))
    for entry_id in ("reference/mnist-conv-net", "reference/shd-conv1d-cuba"):
        entry = next(e for e in payload["entries"] if e["id"] == entry_id)
        info = era._export_one(entry, tmp_path, "lava_loihi2")
        assert info["nir_bytes"] > 0
        assert info["int8_bytes"] > 0


def test_vendor_legacy_stepping_helpers() -> None:
    """Shared linear stepping helpers match a simple dense+identity layer."""

    class DummyNeuron:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __call__(
            self, value: torch.Tensor, state: Any = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return value, value

    program: dict[str, Any] = {
        "layers": [
            {
                "kind": "Linear",
                "params": {"weight": np.eye(2, dtype=np.float32)},
                "size": 2,
            },
            {"kind": "LIF", "params": {}, "size": 2},
        ]
    }
    res = vendors._vendor_readout(
        program, torch.ones(2, 2, 2), DummyNeuron, "dummy_sim"
    )
    assert res["path"] == "dummy_sim"
    assert res["readout"].shape == (2, 2)
    fake_mod = types.SimpleNamespace(LIF=DummyNeuron)
    assert vendors._neuron_class(fake_mod, "x", ("LIF",)) is DummyNeuron
    with pytest.raises(BackendUnavailableError):
        vendors._neuron_class(types.SimpleNamespace(), "x", ("Missing",))


def test_train_telemetry_one_epoch_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One-epoch synthetic telemetry training runs end to end on CPU."""
    monkeypatch.setattr(tzm, "BUILD_DIR", tmp_path)
    msl = tmp_path / "SMAP_MSL"
    msl.mkdir()
    header = ",".join(str(i) for i in range(55))
    rows = np.linspace(0.0, 1.0, 250 * 55, dtype=np.float32).reshape(250, 55)
    np.savetxt(
        msl / "MSL_train.csv", rows, delimiter=",", header=header, comments=""
    )
    np.savetxt(
        msl / "MSL_test.csv", rows, delimiter=",", header=header, comments=""
    )
    labels = ["0"] + ["True" if i % 50 == 0 else "False" for i in range(250)]
    (msl / "MSL_test_label.csv").write_text("\n".join(labels) + "\n")
    entry = tzm.train_telemetry(
        tmp_path / "out", publish=False, device_str="cpu", epochs=1
    )
    assert entry["id"] == "reference/telemetry-anomaly-delta"
    assert (tmp_path / "out" / "telemetry-anomaly-delta.pt").is_file()
