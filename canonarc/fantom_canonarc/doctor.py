"""Environment / provenance audit for the FANToM + CanonArc harness.

Run this before or after upgrading CanonArc to see exactly which checkout is
installed, whether the copied dataset is present, and which environment keys the
selected backends will find.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from fantom_canonarc.config import (
    CANONARC_REPO_HINT,
    DATA_DIR_PATH,
    PROJECT_ROOT,
    load_env_files,
)


def _mask(value: str | None) -> str:
    if not value:
        return "<unset>"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}…{value[-4:]}"


def _git(*args: str, cwd: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "<git unavailable>"
    if proc.returncode != 0:
        return "<not a git checkout>"
    return proc.stdout.strip()


def _canonarc_info() -> dict:
    try:
        import canonarc
    except ImportError as exc:
        return {"installed": False, "error": str(exc)}

    path = Path(canonarc.__file__).resolve()
    repo_root = path.parent.parent.parent
    try:
        version = metadata.version("canonarc")
    except metadata.PackageNotFoundError:
        version = getattr(canonarc, "__version__", "<unknown>")
    dirty = _git("status", "--porcelain", cwd=repo_root)
    return {
        "installed": True,
        "version": version,
        "path": str(path),
        "repo_root": str(repo_root),
        "commit": _git("rev-parse", "HEAD", cwd=repo_root),
        "dirty": bool(dirty),
    }


def collect_report() -> dict:
    load_env_files()
    canonarc_info = _canonarc_info()
    dataset = DATA_DIR_PATH / "fantom" / "fantom_v1.json"
    built = DATA_DIR_PATH / "fantom" / ".built"
    env_keys = [
        "DEEPSEEK_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "LMSTUDIO_API_KEY",
        "LMSTUDIO_BASE_URL",
    ]
    return {
        "python": sys.version.split()[0],
        "repo_root": str(PROJECT_ROOT),
        "canonarc": canonarc_info,
        "canonarc_sibling_checkout": {
            "path": str(CANONARC_REPO_HINT),
            "exists": CANONARC_REPO_HINT.exists(),
            "commit": _git("rev-parse", "HEAD", cwd=CANONARC_REPO_HINT) if CANONARC_REPO_HINT.exists() else "<missing>",
        },
        "dataset": {
            "path": str(dataset),
            "exists": dataset.exists(),
            "size_bytes": dataset.stat().st_size if dataset.exists() else 0,
            "built_marker": built.exists(),
        },
        "env": {key: _mask(os.getenv(key)) for key in env_keys},
    }


def print_report(report: dict) -> None:
    print(f"Python:      {report['python']}")
    print(f"Repo root:   {report['repo_root']}")
    print()
    canonarc = report["canonarc"]
    if canonarc["installed"]:
        print(f"CanonArc:    {canonarc['version']}  ({canonarc['path']})")
        print(f"  repo:      {canonarc['repo_root']}")
        print(f"  commit:    {canonarc['commit']}")
        print(f"  dirty:     {canonarc['dirty']}")
    else:
        print(f"CanonArc:    NOT INSTALLED ({canonarc['error']})")
    sibling = report["canonarc_sibling_checkout"]
    print(f"  sibling:   {sibling['path']} (exists={sibling['exists']}, commit={sibling['commit']})")
    print()
    dataset = report["dataset"]
    status = "OK" if dataset["exists"] else "MISSING"
    print(f"Dataset:     {status}  {dataset['path']} ({dataset['size_bytes']:,} bytes)")
    print(f"  .built:    {dataset['built_marker']}")
    print()
    print("Environment keys:")
    for key, value in report["env"].items():
        print(f"  {key:<20} {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if CanonArc or the copied dataset is missing",
    )
    args = parser.parse_args(argv)

    report = collect_report()
    print_report(report)

    if args.strict and (not report["canonarc"]["installed"] or not report["dataset"]["exists"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
