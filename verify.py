#!/usr/bin/env python3
"""Check the SHA-256 source inventory and optionally the installed lab."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
MANIFEST = "MANIFEST.sha256"


def source_digest(root, name):
    relative = Path(name)
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Invalid source path: {name}")
    if not path.is_file():
        raise ValueError(f"Missing source file: {name}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_files(root):
    root = root.resolve()
    seen = set()
    for line in (root / MANIFEST).read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in seen or name == MANIFEST:
            raise ValueError(f"Invalid manifest entry: {name}")
        if source_digest(root, name) != digest:
            raise ValueError(f"Source digest differs: {name}")
        seen.add(name)
    if not seen:
        raise ValueError("Empty distribution manifest")
    return len(seen)


def refresh_manifest(root):
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    sources = sorted(set(output.decode("utf-8").split("\0")) - {"", MANIFEST})
    if not sources:
        raise ValueError("No tracked source files found")
    rows = [f"{source_digest(root, name)}  {name}\n" for name in sources]
    (root / MANIFEST).write_text("".join(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-manifest", action="store_true", help="rewrite the manifest from tracked Git files")
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    if args.refresh_manifest:
        refresh_manifest(ROOT)
    count = verify_files(ROOT)
    if args.require_ready:
        lab = ROOT / "lab"
        subprocess.run(
            [lab / ".venv/bin/python", "-B", "-c", "import torch, ripser, gph; import ph, rtd, rtdae"],
            cwd=lab, check=True,
        )
        for sample in ("toy-residual-001", "digits-heldout-001"):
            subprocess.run(
                [lab / "atlas-lab", "atlas", "validate", lab / "runs" / sample / "ATLAS_EXPORT.json"],
                cwd=lab, check=True,
            )
    print(f"{count} distribution files verified (SHA-256).")


if __name__ == "__main__":
    main()
