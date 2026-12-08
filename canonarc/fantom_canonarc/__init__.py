"""FANToM + CanonArc integration package.

The upstream FANToM benchmark code (``eval_fantom.py``, ``agents/``, ``task/``)
is intentionally left untouched at the repository root.  Everything needed to
run the CanonArc epistemic/POV evaluation lives here so it can be upgraded,
audited, or removed independently of the upstream tree.

Entry points::

    python canonarc/scripts/eval_fantom_canonarc.py  # CanonArc-projected evaluation
    python canonarc/scripts/eval_fantom_raw.py       # resumable raw baseline (same metrics)
    python canonarc/scripts/run_benchmark.py         # raw + CanonArc, per-model caching
    python canonarc/scripts/oracle_rescore.py        # diagnostic oracle re-score

Generated artifacts (reports, caches, logs, scratch) are written under
``canonarc/outputs/``, which is git-ignored.

The CanonArc library itself is an external dependency; install it from the
local checkout with ``pip install -e ../canonarc``.
"""

from __future__ import annotations

from fantom_canonarc.config import ensure_project_on_path

# Make the upstream top-level modules (``agents``, ``task``) importable as soon
# as any fantom_canonarc submodule is imported, including from a console script
# whose working directory is not the repository root.
ensure_project_on_path()

__version__ = "0.1.0"

__all__ = ["__version__"]
