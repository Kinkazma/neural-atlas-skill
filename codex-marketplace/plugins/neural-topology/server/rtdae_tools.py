"""MCP entry points for the local RTD-AE training and encoding workflow."""

from argparse import Namespace
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Literal


Device = Literal["cpu", "mps"]
Generators = Literal["cpu", "metal"]
Dataset = Literal["digits", "toy", "json"]


@dataclass
class TrainingOptions:
    """Model, optimizer and cohort options. All fields are optional."""

    epochs: int = 8
    device: Device = "cpu"
    seed: int = 4242
    eval_examples: int = 40
    latent_dim: int = 2
    width: int = 32
    depth: int = 3
    batch_size: int = 32
    learning_rate: float = 0.002
    weight_decay: float = 0.01
    topology_weight: float = 0.02
    warmup_epochs: int = 2
    every_n_batches: int = 1
    learned_scale: bool = False


@dataclass
class TopologyOptions:
    """Explicit RTD-AE H1 filtration, gradient, and generator backend."""

    filtration: Literal["minimum", "maximum", "minmax"] = "minimum"
    construction: Literal["repository-dense", "paper-triangular"] = "repository-dense"
    gradient: Literal["ordinary", "repository", "paper-bypass"] = "ordinary"
    quantile: float | None = None
    card: int | None = 50
    p: float = 1.0
    generators: Generators = "cpu"
    distance_scaling: Literal["none", "repository"] = "none"
    smooth_neighbors: int = 0
    smooth_beta: float = 1.0


def register(mcp, runner):
    @mcp.tool(annotations={
        "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False,
    })
    async def fit_rtd_autoencoder(
        output_path: str,
        dataset: Dataset = "digits",
        data_path: str | None = None,
        training: TrainingOptions | None = None,
        topology: TopologyOptions | None = None,
    ) -> dict:
        """Fit a local RTD-AE and save a new checkpoint.

        Use toy (synthetic ring), digits (bundled handwritten digits), or json.
        JSON requires a local data_path containing features, ids, train_ids,
        holdout_ids, and optionally provenance (observed or synthetic).
        Cohort IDs must be disjoint. Use absolute paths, including output_path.
        Model/autograd device and H1 generator backend can be selected
        independently. Omitted settings use the defaults in the tool schema.
        """
        return await runner.request("fit_rtd_autoencoder", {
            "output_path": output_path,
            "dataset": dataset,
            "data_path": data_path,
            "training": asdict(training) if training is not None else {},
            "topology": asdict(topology) if topology is not None else {},
        }, timeout=840)

    @mcp.tool(annotations={
        "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False,
    })
    async def evaluate_rtd_autoencoder(
        checkpoint_path: str,
        data_path: str | None = None,
        device: Device | None = None,
        generators: Generators | None = None,
        output_path: str | None = None,
    ) -> dict:
        """Recompute held-out reconstruction and topology metrics.

        Use an absolute checkpoint path from fit or resume. For relocated JSON
        data, pass an absolute data_path matching the checkpoint fingerprint.
        Device and generator overrides apply only to this evaluation.
        Specify a new absolute output_path to save the full JSON report.
        """
        return await runner.request("evaluate_rtd_autoencoder", {
            "checkpoint_path": checkpoint_path,
            "data_path": data_path,
            "device": device,
            "generators": generators,
            "output_path": output_path,
        })

    @mcp.tool(annotations={
        "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False,
    })
    async def resume_rtd_autoencoder(
        checkpoint_path: str,
        output_path: str,
        epochs: int,
        data_path: str | None = None,
    ) -> dict:
        """Continue an RTD-AE checkpoint for additional epochs.

        Use absolute paths. Resume keeps the original model, optimizer,
        settings and training partition. A relocated JSON data_path must
        match the recorded fingerprint. The new checkpoint has its own path.
        """
        return await runner.request("resume_rtd_autoencoder", {
            "checkpoint_path": checkpoint_path,
            "output_path": output_path,
            "epochs": epochs,
            "data_path": data_path,
        }, timeout=840)

    @mcp.tool(annotations={
        "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False,
    })
    async def encode_rtd_autoencoder(
        checkpoint_path: str,
        data_path: str | None = None,
        device: Device | None = None,
        reconstruct: bool = False,
        output_path: str | None = None,
    ) -> dict:
        """Encode aligned features with a saved RTD-AE.

        Use absolute paths. Supply JSON with features and ordered ids in
        the checkpoint's input space, or use the saved holdout cohort by
        omitting data_path. Set reconstruct to include reconstructed values
        in an optional new output file. The tool response contains shapes
        and artifact metadata. Supply output_path to retrieve paired arrays.
        """
        return await runner.request("encode_rtd_autoencoder", {
            "checkpoint_path": checkpoint_path,
            "data_path": data_path,
            "device": device,
            "reconstruct": reconstruct,
            "output_path": output_path,
        })


OPERATIONS = frozenset({
    "fit_rtd_autoencoder", "evaluate_rtd_autoencoder",
    "resume_rtd_autoencoder", "encode_rtd_autoencoder",
})


def _path(value, label):
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute local path")
    return path


def _require_regular(path, label):
    if path is not None and not path.is_file():
        raise ValueError(f"{label} must refer to a local regular file")


def _dataset_summary(dataset):
    return {key: value for key, value in dataset.items() if key != "topology_holdout_ids"}


def _fit_summary(result):
    return {
        "checkpoint_path": result["checkpoint"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "model_sha256": result["model_sha256"],
        "epochs_completed": result["epochs_completed"],
        "configuration": result["configuration"],
        "dataset": _dataset_summary(result["dataset"]),
        "last_epoch": result["history"][-1],
        "evaluation": result["evaluation"],
    }


def _save_json(result, path):
    if path is None:
        return None
    from rtdae.__main__ import _digest, _new_output

    with _new_output(path) as stream:
        content = json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
        stream.write(content.encode("utf-8"))
    return {"path": str(path), "sha256": _digest(path), "size_bytes": path.stat().st_size}


def execute(operation_name, payload):
    """Execute one whitelisted operation in the lab runtime, without a CLI child."""
    if operation_name not in OPERATIONS:
        raise ValueError(f"unknown RTD-AE operation: {operation_name}")
    from rtdae.__main__ import _data, _digest, _encode, _fit
    from rtdae.topology import AELossConfig
    from rtdae.training import FitConfig, evaluate_model, load_checkpoint, load_model

    data = _path(payload.get("data_path"), "data_path")
    output = _path(payload.get("output_path"), "output_path")
    checkpoint_path = _path(payload.get("checkpoint_path"), "checkpoint_path")
    _require_regular(data, "data_path")
    _require_regular(checkpoint_path, "checkpoint_path")
    if output is not None and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"output already exists: {output}")

    if operation_name == "fit_rtd_autoencoder":
        if output is None:
            raise ValueError("output_path is required to fit")
        settings = dict(payload.get("training", {}))
        epochs = settings.pop("epochs", TrainingOptions.epochs)
        config = FitConfig(
            dataset=payload.get("dataset", "digits"), data_path=str(data) if data else None,
            loss=AELossConfig(**payload.get("topology", {})), **settings,
        )
        result = _fit(Namespace(output=output, data=data, epochs=epochs), config=config)
        return _fit_summary(result)

    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required")
    checkpoint, config = load_checkpoint(checkpoint_path)
    if data is None and config.data_path:
        _require_regular(_path(config.data_path, "checkpoint data_path"), "checkpoint data_path")
    if operation_name == "resume_rtd_autoencoder":
        if output is None:
            raise ValueError("output_path is required to resume")
        args = Namespace(output=output, data=data, epochs=payload["epochs"])
        return _fit_summary(_fit(args, checkpoint, config))

    device = payload.get("device")
    if device is not None:
        config = replace(config, device=device)
    if operation_name == "encode_rtd_autoencoder":
        args = Namespace(data=data, checkpoint=checkpoint_path, reconstruct=payload.get("reconstruct", False))
        result = _encode(args, checkpoint, config)
        count = len(result["ids"])
        return {
            "format": result["format"], "checkpoint_sha256": result["checkpoint_sha256"],
            "model_sha256": result["model_sha256"], "device": result["device"],
            "latent_scale": result["latent_scale"], "latent_shape": [count, config.latent_dim],
            "reconstruction_shape": [count, checkpoint["dataset"]["features"]] if args.reconstruct else None,
            "artifact": _save_json(result, output),
        }

    generators = payload.get("generators")
    if generators is not None:
        config = replace(config, loss=replace(config.loss, generators=generators))
    dataset = _data(config, data, checkpoint)
    model = load_model(checkpoint, config)
    result = {
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": _digest(checkpoint_path),
        "model_sha256": checkpoint["model_sha256"], "dataset": dataset.metadata(),
        "evaluation": evaluate_model(model, config, dataset),
    }
    artifact = _save_json(result, output)
    result["dataset"] = _dataset_summary(result["dataset"])
    return {**result, "artifact": artifact}
