"""Reproducible local models and cohorts for RTD-AE."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rtd import _text_ids


def _network(input_dim: int, output_dim: int, width: int, depth: int) -> nn.Sequential:
    sizes = (input_dim,) + (width,) * depth + (output_dim,)
    layers = []
    for index, (previous, current) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(previous, current))
        if index < depth:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    """Fully connected encoder/decoder with an optional positive latent scale."""

    def __init__(self, input_dim: int, latent_dim: int, width: int, depth: int, learned_scale: bool):
        super().__init__()
        self.encoder = _network(input_dim, latent_dim, width, depth)
        self.decoder = _network(latent_dim, input_dim, width, depth)
        # The raw latent reconstructs the input. Only the distance path and
        # exported scaled embedding use the learned topological scale.
        self.distance_scale = nn.Parameter(torch.ones(()), requires_grad=learned_scale)

    def forward(self, values):
        latent = self.encoder(values)
        return self.decoder(latent), latent


@dataclass(frozen=True)
class Dataset:
    features: torch.Tensor
    ids: tuple[str, ...]
    train: np.ndarray
    holdout: np.ndarray
    topology_holdout: np.ndarray
    sha256: str
    source: str
    provenance: str
    preprocessing: str

    def metadata(self) -> dict:
        return {
            "sha256": self.sha256,
            "source": self.source,
            "provenance": self.provenance,
            "preprocessing": self.preprocessing,
            "features": self.features.shape[1],
            "train_count": len(self.train),
            "holdout_count": len(self.holdout),
            "topology_holdout_ids": [self.ids[i] for i in self.topology_holdout],
        }


def _fingerprint(features, ids, train, holdout):
    description = json.dumps([list(features.shape), ids, train.tolist(), holdout.tolist()], separators=(",", ":"))
    return hashlib.sha256(description.encode() + features.numpy().astype("<f4", copy=False).tobytes()).hexdigest()


def load_dataset(name: str, path: Path | None, topology_examples: int) -> Dataset:
    if path is not None and name != "json":
        raise ValueError("--data is only used for a json dataset")
    if name == "digits":
        from fixtures.digits import SOURCE, dataset

        images, labels, train, holdout, _source_identity = dataset()
        features = images.flatten(1)
        ids = tuple(f"sklearn-digits:{i}" for i in range(len(features)))
        if topology_examples % 10 == 0:
            per_class = topology_examples // 10
            groups = [np.sort(holdout[labels[holdout].numpy() == label])[:per_class] for label in range(10)]
            topology_holdout = np.concatenate(groups)
        else:
            topology_holdout = np.sort(holdout)[:topology_examples]
        source, provenance = SOURCE, "observed"
        preprocessing = "native 8x8 grayscale flattened as float32 and divided by 16"
    elif name == "toy":
        generator = np.random.default_rng(4242)
        angles = np.linspace(0, 2 * np.pi, 160, endpoint=False)
        features = torch.from_numpy(np.column_stack((
            np.cos(angles), np.sin(angles), np.cos(2 * angles) * 0.15,
            np.sin(2 * angles) * 0.15, generator.normal(scale=0.02, size=len(angles)),
        )).astype("float32"))
        ids = tuple(f"ring:{i}" for i in range(len(features)))
        train = np.arange(len(ids))[np.arange(len(ids)) % 4 != 0]
        holdout = np.arange(0, len(ids), 4)
        topology_holdout = holdout[:topology_examples]
        source, provenance = "deterministic-ring-4242", "synthetic"
        preprocessing = "unaltered 5-component ring and harmonics fixture"
    elif name == "json":
        if path is None:
            raise ValueError("a json dataset needs --data")
        if path.stat().st_size > 64*1024*1024:
            raise ValueError("JSON dataset exceeds the 64 MiB local input limit")
        data = json.loads(path.read_bytes())
        ids = _text_ids(data["ids"], "ids")
        features = torch.tensor(data["features"], dtype=torch.float32)
        source, provenance = f"json:{path.name}", data.get("provenance", "observed")
        if provenance not in ("observed", "synthetic"):
            raise ValueError("JSON dataset provenance must be observed or synthetic")
        lookup = {sample_id: i for i, sample_id in enumerate(ids)}
        train = np.array([lookup[key] for key in _text_ids(data["train_ids"], "train_ids")])
        holdout = np.array([lookup[key] for key in _text_ids(data["holdout_ids"], "holdout_ids")])
        topology_holdout = holdout[:topology_examples]
        preprocessing = "recorded JSON input coordinates cast to float32"
    else:
        raise ValueError(f"unknown dataset {name!r}")
    if (features.ndim != 2 or features.shape[0] != len(ids) or not 1 <= features.shape[1] <= 4096
            or not bool(torch.isfinite(features).all())):
        raise ValueError("dataset must contain a finite N×C matrix with a row for each ID")
    if len(train) < 2 or len(holdout) < 2 or np.intersect1d(train, holdout).size:
        raise ValueError("training and held-out cohorts must be disjoint and have at least two samples each")
    if len(topology_holdout) != topology_examples:
        raise ValueError(f"only {len(topology_holdout)} observations satisfy the requested holdout")
    return Dataset(features, ids, train, holdout, topology_holdout,
                   _fingerprint(features, ids, train, holdout), source, provenance, preprocessing)
