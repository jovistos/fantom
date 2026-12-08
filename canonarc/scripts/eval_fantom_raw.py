#!/usr/bin/env python3
"""Resumable raw FANToM baseline (thin entry point).

Uses the harness-patched evaluator in :mod:`fantom_canonarc.eval_base` so raw
runs share the same resumable cache, token statistics, and metrics as CanonArc
runs.  The untouched upstream evaluator remains available as ``eval_fantom.py``.
"""

from fantom_canonarc.raw_cli import main

if __name__ == "__main__":
    main()
