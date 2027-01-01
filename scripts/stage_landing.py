#!/usr/bin/env python3
"""Stage the spikeforge.net landing site and hub catalog into .stage/."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGE_DIR = REPO_ROOT / ".stage"

LANDING_FILES: Tuple[str, ...] = (
    "index.html",
    "i18n.js",
    "locales.js",
    "cta-locales.js",
    "robots.txt",
    "sitemap.xml",
)
LANDING_DIRS: Tuple[str, ...] = ("assets", "privacy")
REQUIRED_STAGED_FILES: Tuple[str, ...] = (
    "index.html",
    "i18n.js",
    "locales.js",
    "cta-locales.js",
    "robots.txt",
    "sitemap.xml",
    "privacy/index.html",
    "hub/index.html",
)
FORBIDDEN_MARKERS: Tuple[str, ...] = ("googletagmanager", "g-km84spck2g")
TEXT_SUFFIXES: Tuple[str, ...] = (".html", ".js", ".css", ".xml", ".txt")


def _ignore_excluded(_directory: str, names: List[str]) -> List[str]:
    """Return test files and CNAME to exclude while copying landing dirs."""
    ignored: List[str] = []
    for name in names:
        lower = name.lower()
        if (
            name == "CNAME"
            or "_test." in lower
            or ".test." in lower
            or lower.startswith("test_")
        ):
            ignored.append(name)
    return ignored


def _verify_staged_tree(stage_dir: Path) -> None:
    """Fail closed if required files are missing or GA4 drift appears."""
    for rel in REQUIRED_STAGED_FILES:
        if not (stage_dir / rel).is_file():
            raise RuntimeError(f"missing required staged file: {rel}")
    assets_dir = stage_dir / "assets"
    if not assets_dir.is_dir() or not any(assets_dir.rglob("*")):
        raise RuntimeError("missing or empty staged assets/ directory")
    for path in stage_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for marker in FORBIDDEN_MARKERS:
            if marker in text:
                rel = path.relative_to(stage_dir)
                raise RuntimeError(
                    f"forbidden tracker marker {marker!r} found in {rel}"
                )


def stage_landing(
    repo_root: Path = REPO_ROOT, stage_dir: Path = DEFAULT_STAGE_DIR
) -> Path:
    """Assemble ``landing/`` and the rendered hub page into ``stage_dir``."""
    landing_dir = repo_root / "landing"
    hub_script = repo_root / "scripts" / "build_hub_page.py"
    if not landing_dir.is_dir():
        raise RuntimeError(f"missing landing directory: {landing_dir}")
    if not hub_script.is_file():
        raise RuntimeError(f"missing hub generator script: {hub_script}")

    for name in LANDING_FILES:
        src = landing_dir / name
        if not src.is_file():
            raise RuntimeError(f"missing required landing file: {src}")
    for dirname in LANDING_DIRS:
        src_dir = landing_dir / dirname
        if not src_dir.is_dir():
            raise RuntimeError(f"missing required landing dir: {src_dir}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for name in LANDING_FILES:
        shutil.copy2(landing_dir / name, stage_dir / name)
    for dirname in LANDING_DIRS:
        shutil.copytree(
            landing_dir / dirname,
            stage_dir / dirname,
            ignore=_ignore_excluded,
        )

    hub_out = stage_dir / "hub" / "index.html"
    subprocess.run(
        [sys.executable, str(hub_script), "--out", str(hub_out)],
        check=True,
        cwd=repo_root,
    )
    _verify_staged_tree(stage_dir)
    return stage_dir


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for staging ``spikeforge.net``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_STAGE_DIR)
    args = parser.parse_args(argv)
    stage_landing(REPO_ROOT, args.out.resolve())
    print(f"stage_landing: staged site in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
