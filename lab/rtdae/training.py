"""Bounded reproducible fitting and held-out evaluation of RTD-AE."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path
import platform
from importlib import metadata
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import mse_loss

from rtd import cpu_distances
from .model import Autoencoder, Dataset
from .topology import AELossConfig, rtd_ae_loss


@dataclass(frozen=True)
class FitConfig:
    dataset: str = "digits"
    data_path: str | None = None
    device: str = "cpu"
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
    loss: AELossConfig = field(default_factory=AELossConfig)

    def __post_init__(self):
        if self.device not in ("cpu", "mps"):
            raise ValueError("device must be cpu or mps")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must fit in a nonnegative uint32")
        if not 2 <= self.batch_size <= 256 or not 2 <= self.eval_examples <= 256:
            raise ValueError("batch size and topology evaluation size must be 2–256")
        if not 1 <= self.latent_dim <= 128 or not 1 <= self.width <= 256 or not 1 <= self.depth <= 6:
            raise ValueError("model supports latent dimension 1–128, width 1–256 and depth 1–6")
        if not 0 <= self.warmup_epochs or not 1 <= self.every_n_batches:
            raise ValueError("warmup must be nonnegative and topology frequency positive")
        for name in ("learning_rate", "weight_decay", "topology_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == "learning_rate" and value == 0):
                raise ValueError(f"invalid {name}")
        if self.learned_scale and self.loss.quantile is not None:
            raise ValueError("learned scale cancels against independent distance quantiles")
        if self.loss.smooth_neighbors >= min(self.batch_size, self.eval_examples):
            raise ValueError("smooth_neighbors must be smaller than batch and evaluation sizes")


def environment() -> dict:
    return {
        "platform": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "dependencies": {name: metadata.version(name) for name in ("scipy", "numpy", "giotto-ph", "scikit-learn")},
    }


def _model(config: FitConfig, data: Dataset) -> Autoencoder:
    if config.device == "mps" or config.loss.generators == "metal":
        from rtd.metal import require_mps

        require_mps()
    if config.latent_dim >= data.features.shape[1]:
        raise ValueError("latent dimension must be less than the input dimension")
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    return Autoencoder(data.features.shape[1], config.latent_dim, config.width,
                       config.depth, config.learned_scale).to(config.device)


def _indices(train_indices, seed, epoch, size):
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(train_indices)
    return [order[start:start+size] for start in range(0, len(order), size)]


def _state_hash(state) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.flatten().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _scale(model: Autoencoder, config: FitConfig):
    return model.distance_scale if config.learned_scale else None


def evaluate_model(model: Autoencoder, config: FitConfig, data: Dataset) -> dict:
    model.eval()
    with torch.no_grad():
        squares = 0.0
        for batch in np.array_split(data.holdout, max(1, math.ceil(len(data.holdout) / 128))):
            values = data.features[batch].to(config.device)
            reconstruction, _ = model(values)
            squares += float(mse_loss(reconstruction, values, reduction="sum"))
        ids = tuple(data.ids[i] for i in data.topology_holdout)
        values = data.features[data.topology_holdout].to(config.device)
        _, latent = model(values)
        loss, trace = rtd_ae_loss(values, latent, ids, ids, config.loss, latent_scale=_scale(model, config), details=False)
        dist_x = cpu_distances(values.cpu().numpy().astype(np.float64))
        dist_y = cpu_distances(latent.cpu().numpy().astype(np.float64))
    rows, cols = np.triu_indices(len(ids), 1)
    a, b = dist_x[rows, cols], dist_y[rows, cols]
    correlation = None if np.ptp(a) == 0 or np.ptp(b) == 0 else float(spearmanr(a, b).statistic)
    neighbor_count = min(5, len(ids) - 1)
    np.fill_diagonal(dist_x, np.inf)
    np.fill_diagonal(dist_y, np.inf)
    nearest_x = np.argsort(dist_x, axis=1, kind="stable")[:, :neighbor_count]
    nearest_y = np.argsort(dist_y, axis=1, kind="stable")[:, :neighbor_count]
    retained = np.mean([len(set(x) & set(y)) / neighbor_count for x, y in zip(nearest_x, nearest_y)])
    return {
        "mse": squares / (len(data.holdout) * data.features.shape[1]),
        "mse_examples": len(data.holdout),
        "topology_examples": len(ids),
        "topology_objective": float(loss),
        "ordinary_selected_bar_score": 0.5 * sum(
            term["selected_bar_score"] for direction in trace["directions"] for term in direction["terms"]
        ),
        "topology": trace,
        "scale": float(model.distance_scale.detach()),
        "distance_spearman": correlation,
        "neighbor_count": neighbor_count,
        "neighbor_retention": float(retained),
    }


def fit(config: FitConfig, data: Dataset, additional_epochs: int, resume: dict | None = None) -> dict:
    if not 1 <= additional_epochs <= 1000:
        raise ValueError("epochs must be in 1–1000")
    if config.topology_weight and len(data.train) < max(2, config.loss.smooth_neighbors + 1):
        raise ValueError("training cohort is too small for the requested topology objective")
    model = _model(config, data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history = []
    first_epoch = 0
    if resume is not None:
        if resume["environment"] != environment():
            raise ValueError("checkpoint runtime differs from the pinned reproducible resume environment")
        model.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        history = list(resume["history"])
        first_epoch = resume["epochs_completed"]

    for epoch in range(first_epoch, first_epoch + additional_epochs):
        model.train()
        started = time.perf_counter()
        total_mse = 0.0
        topology_losses = []
        skipped_topology_batches = 0
        topology_active = config.topology_weight > 0 and epoch >= config.warmup_epochs
        for step, batch in enumerate(_indices(data.train, config.seed, epoch, config.batch_size)):
            values = data.features[batch].to(config.device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, latent = model(values)
            mse = mse_loss(reconstructed, values)
            total_mse += float(mse.detach()) * len(batch)
            loss = mse
            if topology_active and step % config.every_n_batches == 0:
                if len(batch) > max(1, config.loss.smooth_neighbors):
                    ids = tuple(data.ids[i] for i in batch)
                    topology, _ = rtd_ae_loss(values, latent, ids, ids, config.loss,
                                              latent_scale=_scale(model, config), details=False)
                    topology_losses.append(float(topology.detach()))
                    loss = loss + config.topology_weight * topology
                else:
                    skipped_topology_batches += 1
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"nonfinite objective at epoch {epoch} batch {step}")
            loss.backward()
            if any(not bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                raise RuntimeError(f"nonfinite gradient at epoch {epoch} batch {step}")
            optimizer.step()
        history.append({
            "epoch": epoch + 1,
            "reconstruction_mse": total_mse / len(data.train),
            "topology_mean": float(np.mean(topology_losses)) if topology_losses else None,
            "topology_batches": len(topology_losses),
            "topology_batches_skipped_for_size": skipped_topology_batches,
            "seconds": time.perf_counter() - started,
        })

    metrics = evaluate_model(model, config, data)
    states = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    return {
        "format": "sherloq.rtdae.checkpoint.v1",
        "configuration": asdict(config),
        "environment": environment(),
        "dataset": data.metadata(),
        "model": states,
        "model_sha256": _state_hash(states),
        "optimizer": optimizer.state_dict(),
        "epochs_completed": first_epoch + additional_epochs,
        "history": history,
        "evaluation": metrics,
    }


def load_checkpoint(path: Path) -> tuple[dict, FitConfig]:
    result = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(result, dict) or result.get("format") != "sherloq.rtdae.checkpoint.v1":
        raise ValueError("unrecognized RTD-AE checkpoint format")
    config = dict(result["configuration"])
    config["loss"] = AELossConfig(**config["loss"])
    if _state_hash(result["model"]) != result["model_sha256"]:
        raise ValueError("RTD-AE checkpoint tensor fingerprint mismatch")
    return result, FitConfig(**config)


def load_model(checkpoint, config: FitConfig) -> Autoencoder:
    if config.device == "mps":
        from rtd.metal import require_mps

        require_mps()
    model = Autoencoder(checkpoint["dataset"]["features"], config.latent_dim, config.width,
                        config.depth, config.learned_scale).to(config.device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()
