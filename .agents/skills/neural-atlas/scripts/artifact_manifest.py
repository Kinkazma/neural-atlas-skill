#!/usr/bin/env python3
"""Hash explicitly selected local artifacts; never installs or modifies inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

SKIP_PARTS = {'.git', '.venv', 'venv', 'node_modules', '__pycache__', '.pytest_cache'}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def collect(root: Path, names: list[str], all_files: bool, output: Path | None,
            provenance: str) -> dict:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError('root must be a directory')
    if all_files and names:
        raise ValueError('choose explicit files or --all, not both')
    if all_files:
        candidates = []
        for current, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_PARTS)
            candidates.extend(Path(current) / name for name in files)
    else:
        candidates = [root / name for name in names]
    out_resolved = output.resolve() if output else None
    seen: set[str] = set()
    artifacts = []
    for candidate in sorted(candidates, key=str):
        relative = candidate.relative_to(root)
        if all_files and any(part in SKIP_PARTS for part in relative.parts):
            continue
        if candidate.is_dir():
            if all_files:
                continue
            raise ValueError(f'explicit input must be a file: {relative}')
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError(f'input escapes root: {relative}')
        if not resolved.is_file():
            raise ValueError(f'not a regular file: {relative}')
        if out_resolved is not None and resolved == out_resolved:
            continue
        rel = relative.as_posix()
        if '..' in relative.parts:
            raise ValueError(f'input must not contain parent traversal: {rel}')
        if rel in seen:
            continue
        seen.add(rel)
        digest = sha256_file(resolved)
        stable_id = 'artifact:' + hashlib.sha256((rel + '\0' + digest).encode('utf-8')).hexdigest()
        artifacts.append({'id': stable_id, 'path': rel,
                          'sha256': digest,
                          'size_bytes': resolved.stat().st_size,
                          'provenance': provenance})
    if not artifacts:
        raise ValueError('no files selected')
    return {'schema_version': '1.0',
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'artifacts': artifacts}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--all', action='store_true', help='hash all files except common caches')
    parser.add_argument('--provenance', choices=['observed', 'synthetic', 'reference'], default='observed')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('files', nargs='*', help='paths relative to --root')
    args = parser.parse_args()
    try:
        result = collect(args.root, args.files, args.all, args.output, args.provenance)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        if args.output:
            with args.output.open('w' if args.overwrite else 'x', encoding='utf-8') as handle:
                handle.write(payload)
        else:
            print(payload, end='')
    except (OSError, ValueError) as error:
        parser.exit(2, f'error: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
