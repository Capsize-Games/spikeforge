#!/usr/bin/env python3
"""Generate Hugging Face Hub model cards and optionally upload reference weights.

Reads ``spikeforge_hub/models.json`` for every ``source == "reference"`` entry
and writes a self-contained staging directory per model under ``--out``
(default: ``build/hf_staging/``) containing:

- ``README.md`` with valid YAML frontmatter (license, tags, datasets, metrics)
- the checkpoint ``.pt`` file (copied or symlinked)
- optional ``.manifest.json`` and ``.LICENSE`` sidecars when present

Run ``--dry-run`` (the default) without any Hugging Face credentials to inspect
the generated cards. Pass ``--upload --org <hf-org>`` once authenticated via
``hf auth login`` or ``HF_TOKEN`` to create/update the repos on Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "spikeforge_hub" / "models.json"
WEIGHTS_DIR = REPO_ROOT / "spikeforge_hub" / "weights"
DEFAULT_OUT = REPO_ROOT / "build" / "hf_staging"

BASE_TAGS = [
    "spiking-neural-network",
    "snn",
    "neuromorphic",
    "nir",
    "snntorch",
    "pytorch",
    "spikeforge",
]

HF_DATASET_MAP: Dict[str, str] = {
    "mnist": "ylecun/mnist",
    "fashion": "zalando-datasets/fashion_mnist",
    "kmnist": "kmnist",
}


def _repo_slug(entry_id: str) -> str:
    """Convert ``reference/mnist-fc-legacy`` into ``spikeforge-mnist-fc-legacy``."""
    tail = entry_id.split("/", 1)[-1]
    return f"spikeforge-{tail}"


def _yaml_quote(value: str) -> str:
    """Return a double-quoted YAML scalar string."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _render_model_card(entry: Dict[str, Any], repo_id: str) -> str:
    """Render a Hugging Face model card Markdown document with YAML metadata."""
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

    lines: List[str] = [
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
                f"            name: {_yaml_quote(f'Held-out ({samples} samples)' if samples is not None else 'Accuracy')}",
            ]
        )
    lines.append("---")
    lines.append("")
    lines.append(f"# {name}")
    lines.append("")
    lines.append(
        "Reference spiking neural network checkpoint trained and verified by "
        "[SpikeForge](https://spikeforge.net/) "
        "([model hub](https://spikeforge.net/hub/) · "
        "[GitHub](https://github.com/Capsize-Games/spikeforge))."
    )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| Hub ID | `{entry['id']}` |")
    lines.append(f"| Framework | `{entry.get('framework', 'snntorch')}` |")
    lines.append(f"| Topology | `{topology}` |")
    lines.append(f"| Weights file | `{weights}` |")
    if size_bytes is not None:
        lines.append(f"| Size | `{size_bytes}` bytes |")
    if sha256:
        lines.append(f"| SHA-256 | `{sha256}` |")
    if accuracy is not None:
        lines.append(
            f"| Held-out score | **{accuracy}%** ({samples} samples, `{dataset}`) |"
        )
    lines.append(f"| Weights license | `{entry.get('license', '')}` |")
    if dataset_lic:
        lines.append(f"| Training data license | `{dataset_lic}` |")
    lines.append("")
    lines.append("## Notes & Reproduction")
    lines.append("")
    lines.append(notes)
    lines.append("")
    if dataset_attr:
        lines.append("### Dataset Attribution")
        lines.append("")
        lines.append(dataset_attr)
        lines.append("")
    lines.append("## Quickstart")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install spikeforge spikeforge-hub")
    lines.append(f"spikeforge-hub inspect {entry['id']}")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _stage_entry(
    entry: Dict[str, Any], out_dir: Path, org: str
) -> tuple[str, Path]:
    """Write model card + weight files into ``out_dir/<slug>/``."""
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
    return repo_id, target


def _upload_staged(repo_id: str, folder: Path) -> None:
    """Create the HF repo if needed and upload the staged folder."""
    from huggingface_hub import HfApi  # type: ignore[import-untyped]

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish SpikeForge reference checkpoint",
    )


def main(argv: List[str] | None = None) -> int:
    """Stage (and optionally upload) all reference catalog models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", default="Capsize-Games")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--upload",
        action="store_true",
        help="upload staged folders to Hugging Face Hub (requires auth)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="stage cards locally without uploading (default when --upload is unset)",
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
        repo_id, folder = _stage_entry(entry, out_dir, args.org)
        if do_upload:
            _upload_staged(repo_id, folder)
            print(f"uploaded {repo_id}")
        else:
            print(f"staged {repo_id} -> {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
