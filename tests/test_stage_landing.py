"""Tests for scripts/stage_landing.py and staged landing output."""

import shutil
from pathlib import Path

import pytest

from scripts.stage_landing import stage_landing

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_stage_landing_builds_complete_site(tmp_path: Path) -> None:
    """Staging emits all required landing, hub, and beacon files."""
    stage_dir = tmp_path / ".stage"
    stage_landing(REPO_ROOT, stage_dir)

    for rel in (
        "index.html",
        "privacy/index.html",
        "hub/index.html",
        "sitemap.xml",
        "robots.txt",
        "i18n.js",
        "locales.js",
        "cta-locales.js",
    ):
        assert (stage_dir / rel).is_file(), rel

    assert not (stage_dir / "CNAME").exists()
    assert not (stage_dir / "i18n_test.js").exists()

    index_html = (stage_dir / "index.html").read_text(encoding="utf-8")
    privacy_html = (stage_dir / "privacy" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "stats.capsize.online/capsize-count.js" in index_html
    assert "stats.capsize.online/capsize-count.js" in privacy_html
    assert "G-KM84SPCK2G" not in index_html

    for html_path in stage_dir.rglob("*.html"):
        lower = html_path.read_text(encoding="utf-8").lower()
        assert "gtag" not in lower, html_path
        assert "googletagmanager" not in lower, html_path


def test_stage_landing_fails_closed_on_missing_source(
    tmp_path: Path,
) -> None:
    """Missing required landing files raise RuntimeError."""
    shutil.copytree(REPO_ROOT / "landing", tmp_path / "landing")
    (tmp_path / "scripts").mkdir()
    shutil.copy2(
        REPO_ROOT / "scripts" / "build_hub_page.py",
        tmp_path / "scripts" / "build_hub_page.py",
    )
    (tmp_path / "landing" / "robots.txt").unlink()
    with pytest.raises(RuntimeError, match="missing required landing file"):
        stage_landing(tmp_path, tmp_path / ".stage")


def test_stage_landing_fails_closed_on_ga4_drift(tmp_path: Path) -> None:
    """Any googletagmanager/G-KM84SPCK2G marker in staged HTML fails."""
    shutil.copytree(REPO_ROOT / "landing", tmp_path / "landing")
    (tmp_path / "scripts").mkdir()
    for mod in (
        "build_hub_page.py",
        "build_hub_page_cells.py",
        "build_hub_page_render.py",
        "build_hub_page_style.py",
    ):
        shutil.copy2(REPO_ROOT / "scripts" / mod, tmp_path / "scripts" / mod)
    shutil.copytree(REPO_ROOT / "spikeforge_hub", tmp_path / "spikeforge_hub")
    idx = tmp_path / "landing" / "index.html"
    idx.write_text(
        idx.read_text(encoding="utf-8") + "<!-- googletagmanager -->",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="forbidden tracker marker"):
        stage_landing(tmp_path, tmp_path / ".stage")
