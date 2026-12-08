"""Repository paths and environment bootstrap.

Everything the CanonArc integration needs to know about *where things live* is
defined here, so the upstream FANToM files never have to be edited just to point
the harness at a different output directory.

Layout::

    <repo root>/
        eval_fantom.py              # upstream FANToM, untouched
        agents/                     # upstream FANToM, untouched
        task/                       # upstream FANToM, untouched
        data/fantom/fantom_v1.json  # benchmark dataset (copied)
        data/results/               # default report output (git-ignored)
        data/cache/                 # resumable benchmark cache (git-ignored)
        fantom_canonarc/            # this integration package
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# fantom_canonarc/config.py -> repo root is two parents up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = "data"
DATA_DIR_PATH = PROJECT_ROOT / DATA_DIR
DATA_DIR_PATH_STR = str(DATA_DIR_PATH)

# Default report / inference output directory (same default as FANToM upstream).
EVAL_DIR_PATH = str(DATA_DIR_PATH / "results")

# Resumable per-model benchmark cache.
DEFAULT_CACHE_ROOT = DATA_DIR_PATH / "cache"
RESULTS_DIR = DATA_DIR_PATH / "results"

# Disk cache for CanonArc presence/recap segments extracted once per conversation.
DEFAULT_PRESENCE_CACHE_DIR = os.path.join(EVAL_DIR_PATH, "canonarc_presence_cache")

# CanonArc repo used as the source for the editable install / upgrade checks.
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
    """Load ``<repo>/.env``, then fall back to ``../canonarc/.env``.

    Values already present in the process environment always win; this mirrors
    the behaviour of the legacy ``agents/openai_compat.py`` loader.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a declared dependency
        return

    local_env = PROJECT_ROOT / ".env"
    sibling_env = CANONARC_REPO_HINT / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=False)
    if sibling_env.exists():
        load_dotenv(sibling_env, override=False)


ensure_project_on_path()
