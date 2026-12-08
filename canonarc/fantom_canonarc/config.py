"""Repository paths and environment bootstrap.

Everything the CanonArc integration needs to know about *where things live* is
defined here, so the upstream FANToM files never have to be edited just to point
the harness at a different output directory.

Layout::

    <repo root>/                        # upstream FANToM, untouched
        eval_fantom.py
        agents/                         # upstream FANToM agents
        task/                           # upstream FANToM dataset loader
        data/fantom/fantom_v1.json      # upstream benchmark dataset (read-only input)
        .gitignore
        canonarc/                       # everything this fork adds
            fantom_canonarc/            # this integration package
            tests/
            scripts/
            docs/
            report/
            outputs/                    # generated at runtime (git-ignored)
                results/                # default report output
                cache/                  # resumable benchmark cache
                logs/
                tmp/
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# canonarc/fantom_canonarc/config.py -> repo root is three parents up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Root of the fork-only tree: <repo root>/canonarc.
FORK_ROOT = PROJECT_ROOT / "canonarc"

# Upstream FANToM dataset copied into the repo (tracked, read-only input).
DATA_DIR = "data"
DATA_DIR_PATH = PROJECT_ROOT / DATA_DIR
DATA_DIR_PATH_STR = str(DATA_DIR_PATH)

# Everything generated at runtime lives under canonarc/outputs (git-ignored).
OUTPUT_ROOT = FORK_ROOT / "outputs"

# Default report / inference output directory.
EVAL_DIR_PATH = str(OUTPUT_ROOT / "results")

# Resumable per-model benchmark cache.
DEFAULT_CACHE_ROOT = OUTPUT_ROOT / "cache"
RESULTS_DIR = OUTPUT_ROOT / "results"

# Disk cache for CanonArc presence/recap segments extracted once per conversation.
DEFAULT_PRESENCE_CACHE_DIR = os.path.join(EVAL_DIR_PATH, "canonarc_presence_cache")

# The external CanonArc library checkout, a sibling of this repository
# (``WORK/canonarc``).  Not to be confused with ``<repo root>/canonarc``, which
# is this fork's own directory.
CANONARC_REPO_HINT = PROJECT_ROOT.parent / "canonarc"


def ensure_project_on_path() -> None:
    """Make upstream ``agents``/``task`` importable no matter where Python starts.

    The upstream FANToM repository is not a Python package (it is a set of
    top-level modules and namespace packages).  Adding the repo root to
    ``sys.path`` keeps our package importable from any working directory without
    adding ``__init__.py`` files to the upstream tree.
    """
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_env_files() -> None:
    """Load ``canonarc/.env``, then fall back to ``../canonarc/.env``.

    The fork's own ``.env`` lives next to its ``pyproject.toml``; the legacy
    ``<repo root>/.env`` is still honoured for checkouts created before the
    split.  Values already present in the process environment always win.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a declared dependency
        return

    env_files = (FORK_ROOT / ".env", PROJECT_ROOT / ".env", CANONARC_REPO_HINT / ".env")
    for env_file in env_files:
        if env_file.exists():
            load_dotenv(env_file, override=False)


ensure_project_on_path()
