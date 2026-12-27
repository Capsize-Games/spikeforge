"""Repository root, and ``sys.path`` setup for direct script runs.

``python scripts/run_r1_benchmarks.py`` from a fresh checkout puts
``scripts/`` (not the repo root) on ``sys.path``, so the
``spikeforge`` package the benchmark configs import would not be
found unless the package is installed. Importing this module adds
the repo root (and exposes it as :data:`REPO_ROOT` for the runner's
output paths), keeping the documented invocation working without an
install step.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
