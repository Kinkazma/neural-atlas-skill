#!/usr/bin/env python3
"""Validate a Neural Atlas handoff and its local evidence. No network access."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

PHASES = {'installation', 'rtd', 'integration', 'research'}
PHASE_STATUSES = {'planned', 'running', 'passed', 'partial', 'blocked', 'failed'}
TOOL_STATUSES = {'unverified', 'available', 'validated', 'reference_only', 'deferred', 'blocked', 'excluded'}
PROVENANCE = {'observed', 'synthetic', 'reference'}
HASH_RE = re.compile(r'^[0-9a-f]{64}$')
PHASE_CHECKS = {
    'installation': {'environment_observed', 'core_smoke', 'tool_inventory_complete', 'handoff_reproducible'},
    'rtd': {'definition_frozen', 'cpu_reference_verified', 'backend_status_honest', 'benchmarks_recorded'},
    'integration': {'skill_load_verified', 'adapter_roundtrip', 'atlas_provenance', 'resume_verified'},
    'research': {'baseline_reproduced', 'data_scope_declared', 'family_coverage_documented',
                 'interventions_recorded', 'candidate_strategy_evidenced'},
}
EXECUTION_CHECKS = {'environment_observed', 'core_smoke', 'cpu_reference_verified',
                    'benchmarks_recorded', 'skill_load_verified', 'adapter_roundtrip',
                    'atlas_provenance', 'resume_verified', 'baseline_reproduced',
                    'interventions_recorded'}


def strict_pairs(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f'duplicate JSON key: {key}')
        obj[key] = value
    return obj


def reject_constant(value):
    raise ValueError(f'non-standard JSON number: {value}')


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'non-finite JSON float: {value}')
    return result


def load_json(path: Path):
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError(f'oversized state file: {path.name}')
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=strict_pairs,
                      parse_constant=reject_constant, parse_float=finite_float)


def resolve_inside(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or '\\' in name:
        raise ValueError('artifact path must be a nonempty portable relative path')
    path = Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'absolute/traversing artifact path: {name}')
    target = (root / path).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f'artifact is not a regular file within root: {name}')
    return target


def sha256_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def validate(root: Path, require_ready: bool = False) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    checked = 0
    try:
        root = root.resolve(strict=True)
        state = load_json(resolve_inside(root, 'state/SESSION_STATE.json'))
        tool_state = load_json(resolve_inside(root, 'state/TOOLS_STATUS.json'))
        handoff = resolve_inside(root, 'state/HANDOFF.md')
        decisions = resolve_inside(root, 'state/DECISIONS.md')
        experiments = resolve_inside(root, 'state/EXPERIMENTS.jsonl')
        if not handoff.read_text(encoding='utf-8').strip():
            errors.append('HANDOFF.md is empty')
        if not decisions.read_text(encoding='utf-8').strip():
            warnings.append('DECISIONS.md is empty')
        if experiments.stat().st_size > 8 * 1024 * 1024:
            errors.append('EXPERIMENTS.jsonl exceeds the bounded validation size; split the index')
        else:
            run_ids = set()
            for line_number, line in enumerate(experiments.read_text(encoding='utf-8').splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line, object_pairs_hook=strict_pairs,
                                      parse_constant=reject_constant, parse_float=finite_float)
                    ident = item.get('run_id') if isinstance(item, dict) else None
                    if not isinstance(ident, str) or not ident or ident in run_ids:
                        raise ValueError('missing or duplicate run_id')
                    run_ids.add(ident)
                except (ValueError, TypeError) as error:
                    errors.append(f'EXPERIMENTS.jsonl line {line_number}: {error}')
    except (OSError, ValueError, TypeError) as error:
        return {'valid': False, 'errors': [str(error)], 'warnings': [], 'checked_artifacts': 0}

    if not isinstance(state, dict) or not isinstance(tool_state, dict):
        return {'valid': False, 'errors': ['state files must contain JSON objects'],
                'warnings': [], 'checked_artifacts': 0}
    for label, value in [('SESSION_STATE', state), ('TOOLS_STATUS', tool_state)]:
        if value.get('schema_version') != '1.0':
            errors.append(f'{label}: unsupported schema_version')
    phase = state.get('current_phase')
    if not isinstance(phase, str) or phase not in PHASES:
        errors.append('invalid current_phase')
        phase = None
    status = state.get('status')
    if not isinstance(status, str) or status not in PHASE_STATUSES:
        errors.append('invalid phase status')
        status = None
    if not isinstance(state.get('project_name'), str) or not state['project_name'].strip():
        errors.append('project_name must be a nonempty string')
    for key in ('artifacts', 'phase_evidence_ids', 'acceptance_checks', 'next_actions'):
        if key not in state:
            errors.append(f'missing required field: {key}')
    actions = state.get('next_actions')
    if not isinstance(actions, list) or any(not isinstance(x, str) for x in actions):
        errors.append('next_actions must be a string array')
    for key in ('blockers', 'phase_history', 'source_repositories'):
        if key in state and not isinstance(state[key], list):
            errors.append(f'{key} must be an array')
    for key in ('atlas_root_hint', 'resume_command'):
        if state.get(key) is not None and not isinstance(state[key], str):
            errors.append(f'{key} must be a string or null')
    for key in ('created_at', 'updated_at'):
        value = state.get(key)
        if value is None and status == 'planned':
            warnings.append(f'{key} has not been observed yet')
            continue
        try:
            parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
            if parsed.tzinfo is None:
                raise ValueError('timezone required')
        except (AttributeError, TypeError, ValueError):
            errors.append(f'invalid {key}: ISO-8601 with timezone required')

    artifacts = state.get('artifacts')
    valid_evidence: set[str] = set()
    evidence_provenance: dict[str, str] = {}
    all_ids: set[str] = set()
    if not isinstance(artifacts, list):
        errors.append('artifacts must be an array')
        artifacts = []
    for index, item in enumerate(artifacts):
        prefix = f'artifact[{index}]'
        try:
            if not isinstance(item, dict):
                raise ValueError('must be an object')
            ident = item.get('id')
            if not isinstance(ident, str) or not ident:
                raise ValueError('missing id')
            if ident in all_ids:
                raise ValueError(f'duplicate id: {ident}')
            all_ids.add(ident)
            digest = item.get('sha256')
            if not isinstance(digest, str) or not HASH_RE.fullmatch(digest):
                raise ValueError('sha256 must contain 64 lowercase hexadecimal characters')
            if not isinstance(item.get('provenance'), str) or item['provenance'] not in PROVENANCE:
                raise ValueError('invalid provenance')
            target = resolve_inside(root, item.get('path'))
            if sha256_file(target) != digest:
                raise ValueError(f'checksum mismatch: {item.get("path")}')
            if 'size_bytes' in item and item['size_bytes'] != target.stat().st_size:
                raise ValueError('size_bytes mismatch')
            valid_evidence.add(ident)
            evidence_provenance[ident] = item['provenance']
            checked += 1
        except (OSError, ValueError, TypeError) as error:
            errors.append(f'{prefix}: {error}')

    tools = tool_state.get('tools')
    if not isinstance(tools, list):
        errors.append('tools must be an array')
        tools = []
    tool_ids: set[str] = set()
    for index, item in enumerate(tools):
        prefix = f'tool[{index}]'
        if not isinstance(item, dict):
            errors.append(f'{prefix}: must be an object')
            continue
        ident = item.get('id')
        if not isinstance(ident, str) or not ident or ident in tool_ids:
            errors.append(f'{prefix}: missing or duplicate id')
        else:
            tool_ids.add(ident)
        tool_status = item.get('status')
        if not isinstance(tool_status, str) or tool_status not in TOOL_STATUSES:
            errors.append(f'{prefix}: invalid status')
            tool_status = None
        evidence = item.get('evidence_ids', [])
        if not isinstance(evidence, list) or any(not isinstance(x, str) for x in evidence):
            errors.append(f'{prefix}: evidence_ids must be a string array')
            evidence = []
        missing = [e for e in evidence if e not in valid_evidence]
        if missing:
            errors.append(f'{prefix}: missing or invalid evidence: {missing}')
        if tool_status == 'validated' and not evidence:
            errors.append(f'{prefix}: validated without evidence')
        if tool_status == 'validated' and evidence and not any(
                evidence_provenance.get(ref) in {'observed', 'synthetic'} for ref in evidence):
            errors.append(f'{prefix}: a reference document alone does not validate execution')
        if tool_status in {'blocked', 'deferred', 'excluded'} and not item.get('reason'):
            errors.append(f'{prefix}: blocked/deferred/excluded requires a reason')

    phase_evidence = state.get('phase_evidence_ids', [])
    if not isinstance(phase_evidence, list) or any(not isinstance(x, str) for x in phase_evidence):
        errors.append('phase_evidence_ids must be a string array')
        phase_evidence = []
    for ident in phase_evidence:
        if ident not in valid_evidence:
            errors.append(f'phase references missing or invalid evidence: {ident}')
    if status == 'passed' and not phase_evidence:
        errors.append('passed phase requires at least one verified evidence artifact')
    checks = state.get('acceptance_checks', [])
    check_ids: set[str] = set()
    passed_checks: set[str] = set()
    if not isinstance(checks, list):
        errors.append('acceptance_checks must be an array')
        checks = []
    for index, check in enumerate(checks):
        prefix = f'acceptance_check[{index}]'
        if not isinstance(check, dict):
            errors.append(f'{prefix}: must be an object')
            continue
        ident = check.get('id')
        if not isinstance(ident, str) or not ident or ident in check_ids:
            errors.append(f'{prefix}: missing or duplicate id')
            continue
        check_ids.add(ident)
        c_status = check.get('status')
        if not isinstance(c_status, str) or c_status not in {'planned', 'passed', 'blocked', 'failed', 'not_applicable'}:
            errors.append(f'{prefix}: invalid status')
            c_status = None
        refs = check.get('evidence_ids', [])
        if not isinstance(refs, list) or any(not isinstance(x, str) for x in refs):
            errors.append(f'{prefix}: evidence_ids must be a string array')
            refs = []
        missing = [ident for ident in refs if ident not in valid_evidence]
        if missing:
            errors.append(f'{prefix}: missing or invalid evidence: {missing}')
        if c_status == 'passed':
            if not refs:
                errors.append(f'{prefix}: passed without evidence')
            elif not missing:
                provenances = {evidence_provenance.get(ref) for ref in refs}
                if ident == 'environment_observed' and 'observed' not in provenances:
                    errors.append(f'{prefix}: environment_observed needs observed machine evidence')
                elif ident in EXECUTION_CHECKS and not provenances.intersection({'observed', 'synthetic'}):
                    errors.append(f'{prefix}: reference-only evidence cannot establish execution')
                else:
                    passed_checks.add(ident)
        if c_status in {'blocked', 'failed', 'not_applicable'} and not check.get('reason'):
            errors.append(f'{prefix}: non-passing check requires a reason')
    if status == 'passed':
        missing_checks = PHASE_CHECKS.get(phase, set()) - passed_checks
        if missing_checks:
            errors.append(f'passed phase has incomplete required checks: {sorted(missing_checks)}')
    if status in {'partial', 'blocked', 'failed'} and not state.get('next_actions'):
        warnings.append('incomplete phase has no next_actions')
    if require_ready:
        if status != 'passed':
            errors.append('--require-ready needs phase status passed')
        if not phase_evidence:
            errors.append('--require-ready needs evidence')
    if not artifacts:
        warnings.append('no evidence artifacts yet; this is not a validated laboratory')
    if not tools:
        if status == 'passed':
            errors.append('a passed phase requires a nonempty tool inventory')
        else:
            warnings.append('tool inventory is empty')
    return {'valid': not errors, 'errors': errors, 'warnings': warnings,
            'checked_artifacts': checked, 'current_phase': state.get('current_phase'),
            'status': status, 'scope': 'file integrity; does not certify scientific conclusions'}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='ATLAS_ROOT with a state/ directory')
    parser.add_argument('--require-ready', action='store_true', help='also require a passed phase with evidence')
    args = parser.parse_args()
    result = validate(args.root, args.require_ready)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
