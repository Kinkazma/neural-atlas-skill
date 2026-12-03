"""Local MCP adapters for the reusable topological analysis engines."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
from typing import Literal

MAX_INPUT_BYTES = 16 * 1024**2
MAX_OUTPUT_BYTES = 32 * 1024**2
MAX_INLINE_NUMBERS = 4096
MAX_VERTICES = 1024
MAX_RTD_DRAW_SIZE = 511
MAX_RTD_DRAWS = 16
MAX_DISTANCE_OPERATIONS = 200_000_000
MAX_TRIANGLE_CANDIDATES = 900_000_000
PREVIEW_SIZE = 12


def register(mcp, runner) -> None:
    """Register discovery metadata without loading the scientific runtime."""

    @mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False})
    async def persistent_homology(
        input_path: str | None = None,
        points: list[list[float]] | None = None,
        matrix: list[list[float | None]] | None = None,
        backend: Literal["cpu", "metal"] = "cpu",
        threshold: float | None = None,
        verify_cpu: bool = False,
        memory_mib: int | None = None,
        output_path: str | None = None,
    ) -> dict:
        """Find persistent connected components and loops in a point cloud or weighted graph.

        Computes ordinary Vietoris–Rips/flag H0 and H1 over F2 on float32
        filtration weights. Supply inline points, a symmetric hollow matrix
        (zero is an edge, null is missing), or an absolute local JSON path
        containing {"points": [...]} or {"matrix": [...]}.
        CPU is the default. Select metal for Apple GPU reduction and
        verify_cpu to require exact CPU barcode parity on the same weights.
        A finite threshold truncates the filtration. Null deaths then mean
        that the interval survives the observed range. Accepts up to 1024
        vertices. Use a new absolute output_path for full barcodes and
        available critical-edge pairs.
        """
        return await runner.request("persistent_homology", {
            "input_path": input_path,
            "points": points,
            "matrix": matrix,
            "backend": backend,
            "threshold": threshold,
            "verify_cpu": verify_cpu,
            "memory_mib": memory_mib,
            "output_path": output_path,
        })

    @mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False})
    async def representation_topology_divergence(
        input_path: str | None = None,
        x: list[list[float]] | None = None,
        y: list[list[float]] | None = None,
        x_ids: list[str] | None = None,
        y_ids: list[str] | None = None,
        distance_backend: Literal["auto", "cpu", "mps", "metal"] | None = None,
        persistence_backend: Literal["cpu", "metal"] | None = None,
        definition: Literal["paper", "triangular", "legacy_repository"] | None = None,
        normalization: Literal["quantile", "none"] | None = None,
        quantile: float | None = None,
        sample_size: int | None = None,
        repetitions: int | None = None,
        seed: int | None = None,
        verify_cpu: bool = False,
        output_path: str | None = None,
    ) -> dict:
        """Compare the topology of paired neural embeddings or other representations.

        Returns Representation Topology Divergence (RTD), the two directional
        scores and R-Cross-Barcode summaries. Supply X and Y with the same
        unique ordered observation IDs and optionally different feature
        dimensions, or give an absolute JSON input_path containing x, y,
        x_ids and y_ids. The default is the published cone definition with
        separate 0.9 distance quantiles. Explicit options override file
        config. CPU is the default persistence engine. Select Apple Metal
        persistence independently of the distance backend and set verify_cpu
        to compare with the CPU persistence result using the same settings.
        Use sample_size for common paired draws (up to 511 observations each)
        and a new absolute output_path for full diagrams and draw records.
        """
        return await runner.request("representation_topology_divergence", {
            "input_path": input_path,
            "x": x,
            "y": y,
            "x_ids": x_ids,
            "y_ids": y_ids,
            "distance_backend": distance_backend,
            "persistence_backend": persistence_backend,
            "definition": definition,
            "normalization": normalization,
            "quantile": quantile,
            "sample_size": sample_size,
            "repetitions": repetitions,
            "seed": seed,
            "verify_cpu": verify_cpu,
            "output_path": output_path,
        })


def _absolute_path(value, option: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{option} must be an absolute local path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{option} must be an absolute local path")
    return path


def _invalid_json_number(value):
    raise ValueError(f"invalid JSON number {value}; use null for an absent graph edge")


def _json_data(data: object) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _load_input(payload: dict, fields: tuple[str, ...]) -> tuple[dict, str | None]:
    inline = {field: payload[field] for field in fields if payload.get(field) is not None}
    if payload.get("input_path") is None:
        return inline, None
    if inline:
        raise ValueError("supply input_path or inline data, not both")

    path = _absolute_path(payload["input_path"], "input_path")
    # Nonblocking open makes a named pipe fail validation without waiting
    # for a writer. A symlink to a regular file remains a usable source.
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("input_path must refer to a local regular JSON file")
        if info.st_size > MAX_INPUT_BYTES:
            raise ValueError(f"input JSON exceeds {MAX_INPUT_BYTES // (1024**2)} MiB")
        source = stream.read(MAX_INPUT_BYTES + 1)
    if len(source) > MAX_INPUT_BYTES:
        raise ValueError(f"input JSON exceeds {MAX_INPUT_BYTES // (1024**2)} MiB")
    content = json.loads(source.decode("utf-8"), parse_constant=_invalid_json_number)
    if not isinstance(content, dict):
        raise ValueError("input JSON must be an object")
    return content, sha256(source).hexdigest()


def _dimensions(rows, label: str, *, allow_missing: bool = False) -> tuple[int, int]:
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], list) or not rows[0]:
        raise ValueError(f"{label} must be a nonempty rectangular array")
    width = len(rows[0])
    for row in rows:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError(f"{label} must be a nonempty rectangular array")
        for value in row:
            if value is None and allow_missing:
                continue
            if type(value) not in (float, int):
                kind = "finite numbers or null" if allow_missing else "finite numbers"
                raise ValueError(f"{label} must contain only {kind}")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{label} contains a nonfinite or out-of-range number")
    return len(rows), width


def _check_work(vertices: int, distance_work: int, computations: int = 1) -> None:
    if distance_work > MAX_DISTANCE_OPERATIONS:
        raise ValueError("distance workload exceeds the MCP limit; reduce samples or features")
    if math.comb(vertices, 3) * computations > MAX_TRIANGLE_CANDIDATES:
        raise ValueError("filtration workload exceeds the MCP limit; reduce sample_size or repetitions")


def _output_target(payload: dict) -> Path | None:
    if payload.get("output_path") is None:
        return None
    path = _absolute_path(payload["output_path"], "output_path")
    if os.path.lexists(path):
        raise FileExistsError(f"output_path already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError("output_path requires an existing parent directory")
    return path


def _save_output(path: Path | None, result: dict) -> dict | None:
    if path is None:
        return None
    source = _json_data(result) + b"\n"
    if len(source) > MAX_OUTPUT_BYTES:
        raise ValueError(f"result JSON exceeds {MAX_OUTPUT_BYTES // (1024**2)} MiB; reduce sample size")

    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".topology-result-",
                                delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(source)
        # A same-directory hard link publishes the completed file and fails
        # atomically if another request has used the destination in the meantime.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"path": str(path), "sha256": sha256(source).hexdigest(), "bytes": len(source)}


def _add_output(result: dict, output_path: Path | None, full: dict) -> dict:
    artifact = _save_output(output_path, full)
    if artifact is not None:
        result["artifact"] = artifact
    return result


def _check_inline(fingerprint: str | None, cells: int) -> None:
    if fingerprint is None and cells > MAX_INLINE_NUMBERS:
        raise ValueError(f"inline input exceeds {MAX_INLINE_NUMBERS} positions; use input_path")


def _barcode_summary(barcodes: dict) -> dict:
    result = {}
    for dimension, intervals in barcodes.items():
        essential = sum(death is None for _, death in intervals)
        result[dimension] = {
            "finite": len(intervals) - essential,
            "essential": essential,
            "preview": intervals[:PREVIEW_SIZE],
        }
    return result


def _ph(payload: dict) -> dict:
    from ph import persistent_homology

    output = _output_target(payload)
    source, fingerprint = _load_input(payload, ("points", "matrix"))
    has_points, has_matrix = "points" in source, "matrix" in source
    if has_points == has_matrix:
        raise ValueError("supply exactly one of points and matrix")
    label = "points" if has_points else "matrix"
    values = source[label]
    n, columns = _dimensions(values, label, allow_missing=has_matrix)
    if n > MAX_VERTICES:
        raise ValueError(f"persistent_homology accepts at most {MAX_VERTICES} vertices")
    if has_matrix and n != columns:
        raise ValueError("matrix must be square")
    _check_inline(fingerprint, n * columns)
    _check_work(n, math.comb(n, 2) * columns if has_points else 0)
    if fingerprint is None:
        fingerprint = sha256(_json_data({label: values})).hexdigest()

    memory_mib = payload.get("memory_mib")
    if memory_mib is not None and (type(memory_mib) is not int or not 1 <= memory_mib <= 512):
        raise ValueError("memory_mib must be an integer from 1 through 512")
    full = persistent_homology(
        points=values if has_points else None,
        weights=[[math.inf if x is None else x for x in row] for row in values] if has_matrix else None,
        backend=payload.get("backend", "cpu"),
        threshold=payload.get("threshold"),
        verify_cpu=payload.get("verify_cpu", False),
        memory_limit_bytes=memory_mib * 1024**2 if memory_mib is not None else None,
    )
    full["input_sha256"] = fingerprint
    result = {key: value for key, value in full.items() if key not in ("barcodes", "generators")}
    result["barcodes"] = _barcode_summary(full["barcodes"])
    if "generators" in full:
        pairs = full["generators"]["1"]
        result["h1_critical_edges"] = {"count": len(pairs), "preview": pairs[:PREVIEW_SIZE]}
    return _add_output(result, output, full)


_RTD_OPTIONS = {
    "distance_backend": "backend",
    "persistence_backend": "persistence_backend",
    "definition": "definition",
    "normalization": "normalization",
    "quantile": "quantile",
    "sample_size": "sample_size",
    "repetitions": "repetitions",
    "seed": "seed",
}


def _matching_ids(source: dict, count: int) -> None:
    x_ids, y_ids = source["x_ids"], source["y_ids"]
    for label, ids in (("x_ids", x_ids), ("y_ids", y_ids)):
        if not isinstance(ids, list) or len(ids) != count:
            raise ValueError(f"{label} must contain one ID per observation")
        if any(not isinstance(id_, str) or not 1 <= len(id_) <= 256 for id_ in ids):
            raise ValueError(f"{label} must contain nonempty strings of at most 256 characters")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{label} must contain unique IDs")
    if x_ids != y_ids:
        raise ValueError("x_ids and y_ids must be identical and in the same order")


def _rtd(payload: dict) -> dict:
    from rtd import RTDConfig, compare_representations

    output = _output_target(payload)
    fields = ("x", "y", "x_ids", "y_ids")
    source, fingerprint = _load_input(payload, fields)
    if not all(name in source for name in fields):
        raise ValueError("paired RTD requires x, y, x_ids and y_ids")
    n, d_x = _dimensions(source["x"], "x")
    n_y, d_y = _dimensions(source["y"], "y")
    if n != n_y or n < 2:
        raise ValueError("x and y must have the same number of rows, with at least two observations")
    _check_inline(fingerprint, n * (d_x + d_y))
    _matching_ids(source, n)

    file_config = source.get("config", {})
    if not isinstance(file_config, dict) or file_config.keys() - _RTD_OPTIONS.values():
        raise ValueError("config contains unknown RTD options")
    options = dict(file_config)
    for key, target in _RTD_OPTIONS.items():
        if payload.get(key) is not None:
            options[target] = payload[key]
    if "quantile" in options and type(options["quantile"]) not in (int, float):
        raise ValueError("quantile must be a real number")
    config = RTDConfig(**options)
    draw_size = n if config.sample_size is None else config.sample_size
    if draw_size > n:
        raise ValueError("sample_size cannot exceed the population")
    if draw_size > MAX_RTD_DRAW_SIZE:
        raise ValueError(f"use sample_size <= {MAX_RTD_DRAW_SIZE} for a bounded RTD draw")
    if config.repetitions > MAX_RTD_DRAWS:
        raise ValueError(f"RTD allows at most {MAX_RTD_DRAWS} repetitions per call")
    verify_cpu = payload.get("verify_cpu", False)
    if verify_cpu and config.persistence_backend != "metal":
        raise ValueError("verify_cpu compares Metal persistence against CPU")
    checks = config.repetitions * (2 if verify_cpu else 1)
    vertices = 2 * draw_size + int(config.definition == "paper")
    _check_work(vertices, math.comb(draw_size, 2) * (d_x + d_y) * checks, computations=2 * checks)

    if fingerprint is None:
        fingerprint = sha256(_json_data({name: source[name] for name in fields})).hexdigest()
    evidence = [f"input-sha256:{fingerprint}"]
    arguments = tuple(source[name] for name in fields)
    full = compare_representations(*arguments, config, evidence_ids=evidence)
    full["input_sha256"] = fingerprint

    if verify_cpu and full["status"] == "passed":
        reference = compare_representations(
            *arguments, replace(config, persistence_backend="cpu"), evidence_ids=evidence,
        )
        _verify_rtd_parity(full, reference)

    result = {key: value for key, value in full.items() if key not in ("draws", "essential_classes")}
    result["draw_count"] = len(full["draws"])
    result["draw_preview"] = []
    for draw in full["draws"][:3]:
        result["draw_preview"].append({
            "observations": len(draw["indices"]),
            "scales": draw["scales"],
            "directions": [
                {"from": item["from"], "to": item["to"], "score": item["score"],
                 "barcodes": _barcode_summary(item["barcodes"])}
                for item in draw.get("directions", [])
            ],
        })
    return _add_output(result, output, full)


def _verify_rtd_parity(result: dict, reference: dict) -> None:
    def diagrams(data):
        return [
            (draw["indices"], [item["barcodes"] for item in draw["directions"]])
            for draw in data["draws"]
        ]

    if (
        reference["status"] != "passed" or result["score"] != reference["score"]
        or diagrams(result) != diagrams(reference)
    ):
        raise RuntimeError("Metal and CPU RTD differ with the same paired draws and distance backend")
    result["parity"] = {
        "reference": "ripser.py_cpu_f2",
        "matched_identical_draws_and_barcodes": True,
        "distance_backend": result["backends"]["distances"],
    }


def execute(operation_name: str, payload: dict) -> dict:
    """Execute the named operation in the scientific worker process."""
    if not isinstance(payload, dict):
        raise ValueError("topology tool arguments must be an object")
    if "verify_cpu" in payload and type(payload["verify_cpu"]) is not bool:
        raise ValueError("verify_cpu must be a boolean")
    if operation_name == "persistent_homology":
        return _ph(payload)
    if operation_name == "representation_topology_divergence":
        return _rtd(payload)
    raise ValueError(f"unknown topology operation {operation_name!r}")
