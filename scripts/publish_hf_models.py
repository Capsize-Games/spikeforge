#!/usr/bin/env python3
"""Generate Hugging Face Hub model cards and upload reference weights.

Reads ``spikeforge_hub/models.json`` for every ``source == "reference"`` entry
and writes a self-contained staging directory per model under ``--out``
(default: ``build/hf_staging/``) containing:

- ``README.md`` with valid YAML frontmatter (license, tags, datasets, metrics)
- the checkpoint ``.pt`` file (copied)
- optional ``.manifest.json`` and ``.LICENSE`` sidecars when present

Run ``--dry-run`` (the default) without any Hugging Face credentials to inspect
the generated cards. Pass ``--upload --org <hf-org>`` once authenticated via
``hf auth login`` or ``HF_TOKEN`` to create/update repos on Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "spikeforge_hub" / "models.json"
WEIGHTS_DIR = REPO_ROOT / "spikeforge_hub" / "weights"
DEFAULT_OUT = REPO_ROOT / "build" / "hf_staging"
DEFAULT_ARTIFACTS = REPO_ROOT / "build" / "reference_artifacts"

BASE_TAGS = [
    "spiking-neural-network",
    "snn",
    "neuromorphic",
    "nir",
    "snntorch",
    "pytorch",
    "spikeforge",
]

HF_DATASET_MAP: dict[str, str] = {
    "mnist": "ylecun/mnist",
    "fashion": "zalando-datasets/fashion_mnist",
    "kmnist": "kmnist",
}


def _repo_slug(entry_id: str) -> str:
    """Convert ``reference/mnist-fc-legacy`` to a repo slug."""
    tail = entry_id.split("/", 1)[-1]
    return f"spikeforge-{tail}"


def _yaml_quote(value: str) -> str:
    """Return a double-quoted YAML scalar string."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _render_model_card(entry: dict[str, Any], repo_id: str) -> str:
    """Render a Hugging Face model card Markdown with YAML metadata."""
    lic = str(entry.get("license", "bsd-3-clause")).lower()
    dataset = str(entry.get("dataset", "")).strip()
    dataset_lic = str(entry.get("dataset_license", "")).strip()
    dataset_attr = str(entry.get("dataset_attribution", "")).strip()
    topology = str(entry.get("topology", "")).strip()
    weights = str(entry.get("weights", "")).strip()
    sha256 = str(entry.get("sha256", "")).strip()
    size_bytes = entry.get("size_bytes")
    accuracy = entry.get("test_accuracy")
    samples = entry.get("test_samples")
    notes = str(entry.get("notes", "")).strip()
    name = str(entry.get("name", repo_id)).strip()

    tags = list(BASE_TAGS)
    if topology and topology.replace("_", "-").isalnum():
        tags.append(topology.replace("_", "-"))

    lines: list[str] = [
        "---",
        f"license: {lic}",
        "library_name: spikeforge",
        "tags:",
    ]
    for tag in tags:
        lines.append(f"  - {tag}")

    hf_ds = HF_DATASET_MAP.get(dataset)
    if hf_ds:
        lines.append("datasets:")
        lines.append(f"  - {hf_ds}")

    if accuracy is not None:
        metric_name = (
            f"Held-out ({samples} samples)"
            if samples is not None
            else "Accuracy"
        )
        lines.extend(
            [
                "model-index:",
                f"  - name: {_yaml_quote(repo_id)}",
                "    results:",
                "      - task:",
                "          type: image-classification"
                if hf_ds
                else "          type: other",
                "        dataset:",
                f"          name: {_yaml_quote(dataset or 'custom')}",
                f"          type: {_yaml_quote(hf_ds or dataset or 'custom')}",
                "        metrics:",
                "          - type: accuracy",
                f"            value: {accuracy}",
                f"            name: {_yaml_quote(metric_name)}",
            ]
        )
    lines.extend(
        [
            "---",
            "",
            f"# {name}",
            "",
            "Reference spiking neural network checkpoint trained and verified "
            "by [SpikeForge](https://spikeforge.net/) "
            "([model hub](https://spikeforge.net/hub/) · "
            "[GitHub](https://github.com/Capsize-Games/spikeforge)).",
            "",
            "## Summary",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Hub ID | `{entry['id']}` |",
            f"| Framework | `{entry.get('framework', 'snntorch')}` |",
            f"| Topology | `{topology}` |",
            f"| Weights file | `{weights}` |",
        ]
    )
    if size_bytes is not None:
        lines.append(f"| Size | `{size_bytes}` bytes |")
    if sha256:
        lines.append(f"| SHA-256 | `{sha256}` |")
    if accuracy is not None:
        score = f"**{accuracy}%** ({samples} samples, `{dataset}`)"
        lines.append(f"| Held-out score | {score} |")
    lines.append(f"| Weights license | `{entry.get('license', '')}` |")
    if dataset_lic:
        lines.append(f"| Training data license | `{dataset_lic}` |")
    lines.extend(["", "## Notes & Reproduction", "", notes, ""])
    if dataset_attr:
        lines.extend(["### Dataset Attribution", "", dataset_attr, ""])
    lines.extend(
        [
            "## Quickstart",
            "",
            "```bash",
            "pip install spikeforge spikeforge-hub",
            f"spikeforge-hub inspect {entry['id']}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _stage_entry(
    entry: dict[str, Any], out_dir: Path, org: str, artifacts_dir: Path
) -> tuple[str, Path]:
    """Write model card + weight and companion files into ``out_dir``."""
    slug = _repo_slug(str(entry["id"]))
    repo_id = f"{org}/{slug}"
    target = out_dir / slug
    target.mkdir(parents=True, exist_ok=True)

    card = _render_model_card(entry, repo_id)
    (target / "README.md").write_text(card, encoding="utf-8")

    weights_name = str(entry.get("weights") or "")
    if weights_name:
        src = WEIGHTS_DIR / weights_name
        if not src.is_file():
            raise FileNotFoundError(f"missing weights file: {src}")
        shutil.copy2(src, target / weights_name)
        stem, _, _ = weights_name.rpartition(".")
        for suffix in (".manifest.json", ".LICENSE"):
            sidecar = WEIGHTS_DIR / (stem + suffix)
            if sidecar.is_file():
                shutil.copy2(sidecar, target / sidecar.name)
        for suffix in (".nir.json", ".int8.nir.json", ".energy.json"):
            artifact = artifacts_dir / (stem + suffix)
            if artifact.is_file():
                shutil.copy2(artifact, target / artifact.name)
    return repo_id, target


def _upload_staged(repo_id: str, folder: Path) -> None:
    """Create the HF repo if needed and upload the staged folder."""
    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish SpikeForge reference checkpoint",
    )


def main(argv: list[str] | None = None) -> int:
    """Stage (and optionally upload) all reference catalog models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", default="capsize")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument(
        "--upload",
        action="store_true",
        help="upload staged folders to Hugging Face Hub (requires auth)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="stage locally without uploading (default if --upload is unset)",
    )
    args = parser.parse_args(argv)

    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    entries = [
        e for e in payload.get("entries", []) if e.get("source") == "reference"
    ]
    if not entries:
        print("publish_hf_models: no reference entries found")
        return 1

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    do_upload = bool(args.upload and not args.dry_run)

    for entry in entries:
        repo_id, folder = _stage_entry(
            entry, out_dir, args.org, args.artifacts.resolve()
        )
        if do_upload:
            _upload_staged(repo_id, folder)
            print(f"uploaded {repo_id}")
        else:
            print(f"staged {repo_id} -> {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
