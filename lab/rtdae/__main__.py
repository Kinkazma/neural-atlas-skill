"""Train, resume, evaluate and use a local RTD-AE checkpoint."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from rtd import _text_ids
from .model import load_dataset
from .topology import AELossConfig
from .training import FitConfig, evaluate_model, fit, load_checkpoint, load_model


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _new_output(path: Path):
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}-", dir=path.parent) as tmp:
        yield tmp
        tmp.flush()
        os.fsync(tmp.fileno())
        # Publish exclusively. Failure before this point leaves no checkpoint.
        os.link(tmp.name, path)


def _json_output(payload, output: Path | None):
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is not None:
        with _new_output(output) as stream:
            stream.write(content.encode("utf-8"))
    print(content, end="")


def _data(config: FitConfig, path: Path | None = None, checkpoint: dict | None = None):
    source = path or (Path(config.data_path) if config.data_path else None)
    dataset = load_dataset(config.dataset, source, config.eval_examples)
    if checkpoint and dataset.sha256 != checkpoint["dataset"]["sha256"]:
        raise ValueError("dataset and cohort fingerprints differ from the checkpoint")
    return dataset


def _card(value):
    if value == "all":
        return None
    card = int(value)
    if card < 1:
        raise argparse.ArgumentTypeError("card must be a positive integer or all")
    return card


def _new_config(args) -> FitConfig:
    objective = AELossConfig(
        filtration=args.filtration, construction=args.construction, gradient=args.gradient,
        quantile=args.quantile, card=args.card, p=args.p, generators=args.generators,
        distance_scaling=args.distance_scaling, smooth_neighbors=args.smooth_neighbors,
        smooth_beta=args.smooth_beta,
    )
    return FitConfig(
        dataset=args.dataset, data_path=str(args.data.resolve()) if args.data else None, device=args.device,
        seed=args.seed, eval_examples=args.eval_examples, latent_dim=args.latent_dim,
        width=args.width, depth=args.depth, batch_size=args.batch_size,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        topology_weight=args.topology_weight, warmup_epochs=args.warmup_epochs,
        every_n_batches=args.every_n_batches, learned_scale=args.learned_scale, loss=objective,
    )


def _fit(args, checkpoint=None, config: FitConfig | None = None):
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    config = config or _new_config(args)
    if checkpoint is not None and args.data and config.dataset == "json":
        config = replace(config, data_path=str(args.data.resolve()))
    data = _data(config, args.data, checkpoint)
    run = fit(config, data, args.epochs, checkpoint)
    with _new_output(args.output) as stream:
        torch.save(run, stream)
    return {
        "checkpoint": str(args.output),
        "checkpoint_sha256": _digest(args.output),
        **{name: run[name] for name in
           ("configuration", "environment", "dataset", "model_sha256", "epochs_completed", "history", "evaluation")},
    }


def _encode(args, checkpoint, config):
    if args.data:
        if args.data.stat().st_size > 64*1024*1024:
            raise ValueError("encoding input exceeds the 64 MiB local input limit")
        payload = json.loads(args.data.read_bytes())
        ids = _text_ids(payload["ids"], "ids")
        values = torch.tensor(payload["features"], dtype=torch.float32)
    else:
        data = _data(config, checkpoint=checkpoint)
        ids = tuple(data.ids[i] for i in data.topology_holdout)
        values = data.features[data.topology_holdout]
    if (values.shape != (len(ids), checkpoint["dataset"]["features"])
            or not len(ids) or not bool(torch.isfinite(values).all())):
        raise ValueError("encoding requires a finite N×C matrix compatible with the checkpoint")
    model = load_model(checkpoint, config)
    latents = []
    reconstructions = []
    with torch.no_grad():
        for batch in values.split(128):
            recon, latent = model(batch.to(config.device))
            latents.extend((latent * model.distance_scale).cpu().tolist())
            if args.reconstruct:
                reconstructions.extend(recon.cpu().tolist())
    result = {
        "format": "sherloq.rtdae.encoding.v1",
        "checkpoint_sha256": _digest(args.checkpoint),
        "model_sha256": checkpoint["model_sha256"],
        "device": config.device,
        "ids": ids,
        "latents": latents,
        "latent_scale": float(model.distance_scale.detach()),
    }
    if args.reconstruct:
        result["reconstructions"] = reconstructions
    return result


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="train a new local checkpoint")
    train.add_argument("--dataset", choices=("digits", "toy", "json"), default="digits")
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--warmup-epochs", type=int, default=2)
    train.add_argument("--every-n-batches", type=int, default=1)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--eval-examples", type=int, default=40)
    train.add_argument("--latent-dim", type=int, default=2)
    train.add_argument("--width", type=int, default=32)
    train.add_argument("--depth", type=int, default=3)
    train.add_argument("--learning-rate", type=float, default=0.002)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--topology-weight", type=float, default=0.02)
    train.add_argument("--learned-scale", action="store_true")
    train.add_argument("--seed", type=int, default=4242)
    train.add_argument("--gradient", choices=("ordinary", "repository", "paper-bypass"), default="ordinary")
    train.add_argument("--filtration", choices=("minimum", "maximum", "minmax"), default="minimum")
    train.add_argument("--construction", choices=("repository-dense", "paper-triangular"), default="repository-dense")
    train.add_argument("--quantile", type=float)
    train.add_argument("--card", type=_card, default=50, metavar="N|all")
    train.add_argument("--p", type=float, default=1.0)
    train.add_argument("--distance-scaling", choices=("none", "repository"), default="none")
    train.add_argument("--smooth-neighbors", type=int, default=0)
    train.add_argument("--smooth-beta", type=float, default=1.0)

    resume = commands.add_parser("resume", help="continue a checkpoint with unchanged training settings")
    resume.add_argument("--epochs", type=int, required=True, help="additional epochs")
    evaluate = commands.add_parser("evaluate", help="recalculate held-out metrics for a checkpoint")
    encode = commands.add_parser("encode", help="export checkpoint embeddings with ordered IDs")
    encode.add_argument("--reconstruct", action="store_true")
    for command in (train, evaluate, encode, resume):
        command.add_argument("--data", type=Path, help="local JSON data")
        command.add_argument("--output", type=Path, required=command in (train, resume),
                             help="new output path, no overwrite")
    for command in (resume, evaluate, encode):
        command.add_argument("--checkpoint", type=Path, required=True)
    for command in (train, evaluate, encode):
        command.add_argument("--device", choices=("cpu", "mps"), default="cpu" if command is train else None)
    for command in (train, evaluate):
        command.add_argument("--generators", choices=("cpu", "metal"), default="cpu" if command is train else None)
    return parser


def main():
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "fit":
            _json_output(_fit(args), None)
            return
        checkpoint, config = load_checkpoint(args.checkpoint)
        if args.command == "resume":
            _json_output(_fit(args, checkpoint, config), None)
            return
        if args.device:
            config = replace(config, device=args.device)
        if args.command == "encode":
            _json_output(_encode(args, checkpoint, config), args.output)
            return
        if args.generators:
            config = replace(config, loss=replace(config.loss, generators=args.generators))
        data = _data(config, args.data, checkpoint)
        model = load_model(checkpoint, config)
        _json_output({
            "checkpoint_sha256": _digest(args.checkpoint),
            "model_sha256": checkpoint["model_sha256"], "dataset": data.metadata(),
            "evaluation": evaluate_model(model, config, data),
        }, args.output)
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"rtdae: {error}\n")


if __name__ == "__main__":
    main()
