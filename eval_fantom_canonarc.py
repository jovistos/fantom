#!/usr/bin/env python3
"""CanonArc-projected FANToM evaluation (thin entry point).

All logic lives in :mod:`fantom_canonarc`; this file only preserves the CLI
name used by the previous harness so existing commands keep working.
"""

from fantom_canonarc.cli import main

if __name__ == "__main__":
    main()
