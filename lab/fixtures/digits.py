"""Real, labeled 8×8 handwritten digits for fast neural-tool qualification."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

SEED = 4242
SOURCE = "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html"


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, 3, padding=1)
        self.residual = nn.Conv2d(8, 8, 3, padding=1)
        self.channels = nn.ReLU()
        self.classifier = nn.Linear(8 * 4 * 4, 10)

    def forward(self, x):
        early = self.stem(x).relu()
        features = self.channels(early + self.residual(early))
        pooled = torch.nn.functional.avg_pool2d(features, 2)
        return self.classifier(pooled.flatten(1))


def dataset():
    raw = load_digits()
    labels = raw.target.astype("<i8")
    pixels = raw.images.astype("uint8")
    train, holdout = train_test_split(
        np.arange(len(labels)), test_size=.2, random_state=SEED, stratify=labels
    )
    digest = hashlib.sha256(pixels.tobytes() + labels.tobytes()).hexdigest()
    return torch.from_numpy(pixels[:, None]).float() / 16, torch.from_numpy(labels), train, holdout, digest


def train_model(x, labels, train_ids, epochs):
    torch.manual_seed(SEED)
    model = DigitNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=.009)
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        ids = train_ids[torch.randperm(len(train_ids), generator=generator).numpy()]
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]), labels[batch])
            loss.backward()
            optimizer.step()
    return model.eval()


def mps_probe(model, batch, cpu_output):
    if not torch.backends.mps.is_available():
        return {"status": "unavailable"}
    gpu_model = DigitNet().eval().to("mps")
    gpu_model.load_state_dict(model.state_dict())
    gpu_input = batch.to("mps")
    with torch.inference_mode():
        gpu_output = gpu_model(gpu_input).cpu()
    torch.testing.assert_close(gpu_output, cpu_output, rtol=2e-4, atol=2e-4)
    return {"status": "passed", "max_abs_logit_delta": (gpu_output - cpu_output).abs().max().item()}


def paired_features(model, x, labels, holdout):
    # Four real held-out observations of each class, with identical order on both sides.
    ids = np.concatenate([np.sort(holdout[labels[holdout].numpy() == c])[:4] for c in range(10)])
    capture = {}

    def hook(name):
        def store(module, inputs, output):
            del module, inputs
            capture[name] = output.detach().float().mean(dim=(2, 3)).tolist()
        return store

    handles = [
        model.stem.register_forward_hook(hook("stem")),
        model.channels.register_forward_hook(hook("channels")),
    ]
    try:
        with torch.inference_mode():
            model(x[ids])
    finally:
        for handle in handles:
            handle.remove()
    sample_ids = [f"sklearn-digits:{int(i)}" for i in ids]
    return {"x": capture["stem"], "y": capture["channels"], "x_ids": sample_ids, "y_ids": sample_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=22, choices=range(1, 101), metavar="1..100")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    x, labels, train_ids, holdout, digest = dataset()
    assert not np.intersect1d(train_ids, holdout).size
    started = time.perf_counter()
    model = train_model(x, labels, train_ids, args.epochs)
    training_seconds = time.perf_counter() - started

    with torch.inference_mode():
        logits = model(x[holdout])
        predictions = logits.argmax(1)
    correct = (predictions == labels[holdout]).sum().item()
    model_path = args.output / "digits-net.pt"
    torch.save(model.state_dict(), model_path)
    features = paired_features(model, x, labels, holdout)
    (args.output / "paired-representations.json").write_text(json.dumps(features, indent=2) + "\n")
    evidence = {
        "data_kind": "observed",
        "source": SOURCE,
        "dataset_sha256_pixels_u8_plus_targets_i64le": digest,
        "seed": SEED,
        "versions": {"torch": torch.__version__, "sklearn": sklearn.__version__},
        "preprocessing": "8x8 grayscale, float32 divided by 16",
        "train_count": len(train_ids),
        "holdout_count": len(holdout),
        "holdout_ids": holdout.tolist(),
        "holdout_correct": correct,
        "holdout_accuracy": correct / len(holdout),
        "training": {"backend": "cpu", "epochs": args.epochs, "batch_size": 64, "seconds": training_seconds},
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "mps_fp32": mps_probe(model, x[holdout][:32], logits[:32]),
        "paired_layers": {"x": "stem", "y": "channels", "reduction": "spatial mean", "observations": 40},
    }
    (args.output / "digits-qualification.json").write_text(json.dumps(evidence, indent=2) + "\n")
    summary = {k: v for k, v in evidence.items() if k != "holdout_ids"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
