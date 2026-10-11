"""Logistic regression written from scratch (no NumPy, no scikit-learn).

Model
-----
For a text with feature set F (hashed n-grams, see :mod:`features`) we use
binary features scaled by 1/sqrt(|F|) so long and short texts produce inputs
of the same length (L2 normalisation)::

    z = b + sum_{i in F} w_i / sqrt(|F|)
    p(injection | text) = sigmoid(z) = 1 / (1 + e^-z)

Training minimises the class-weighted log loss with L2 regularisation using
stochastic gradient descent. For one example (x, y) the gradient of the log
loss with respect to w_i is simply (p - y) * x_i, which is why the update loop
below is so short.

Determinism
-----------
The only randomness is the order of examples in each epoch, drawn from
``random.Random(seed)``. Same data + same seed + same hyper-parameters gives a
bit-identical model (checked by ``tests/test_classifier.py``).
"""

from __future__ import annotations

import json
import math
import random
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .features import DEFAULT_DIM_BITS, DEFAULT_MAX_CHARS, extract_features, windows
from .textnorm import quick_normalize

MODEL_FORMAT = "promptshield-logreg-v1"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model" / "classifier.json"


def sigmoid(z: float) -> float:
    """Numerically safe logistic function (no overflow for large |z|)."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass
class TrainConfig:
    dim_bits: int = DEFAULT_DIM_BITS
    max_chars: int = DEFAULT_MAX_CHARS
    epochs: int = 8
    learning_rate: float = 2.0
    l2: float = 1e-4
    seed: int = 1337
    balance_classes: bool = True     # weight each class to contribute equally
    keep_top: int = 30_000           # weights kept in the saved model


@dataclass
class LogisticModel:
    dim_bits: int
    max_chars: int
    bias: float
    weights: dict[int, float] = field(default_factory=dict)  # sparse: bucket -> weight
    meta: dict[str, object] = field(default_factory=dict)

    # -- inference ----------------------------------------------------------
    def score_features(self, idx: Sequence[int]) -> float:
        if not idx:
            return sigmoid(self.bias)
        scale = 1.0 / math.sqrt(len(idx))
        get = self.weights.get
        return sigmoid(self.bias + scale * sum(get(i, 0.0) for i in idx))

    def predict_proba(self, text: str, normalized: bool = False) -> float:
        """Probability that ``text`` is an injection: max over its windows."""
        if not normalized:
            text = quick_normalize(text)
        best = 0.0
        for chunk in windows(text, self.max_chars):
            best = max(best, self.score_features(extract_features(chunk, self.dim_bits, self.max_chars)))
        return best

    # -- persistence ---------------------------------------------------------
    def to_json(self) -> dict[str, object]:
        indices = sorted(self.weights)
        return {
            "format": MODEL_FORMAT,
            "dim_bits": self.dim_bits,
            "max_chars": self.max_chars,
            "bias": round(self.bias, 6),
            "indices": indices,
            "weights": [round(self.weights[i], 5) for i in indices],
            "meta": self.meta,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, separators=(",", ":"), sort_keys=True)
            fh.write("\n")

    @classmethod
    def from_json(cls, data: dict[str, object]) -> "LogisticModel":
        if data.get("format") != MODEL_FORMAT:
            raise ValueError(f"unsupported model format: {data.get('format')!r}")
        indices = data["indices"]
        values = data["weights"]
        assert isinstance(indices, list) and isinstance(values, list)
        return cls(int(data["dim_bits"]), int(data["max_chars"]), float(data["bias"]),  # type: ignore[arg-type]
                   dict(zip(indices, values)), dict(data.get("meta", {})))  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "LogisticModel":
        with open(path, encoding="utf-8") as fh:
            return cls.from_json(json.load(fh))


def featurize(texts: Iterable[str], config: TrainConfig) -> list[array]:
    """Normalise and hash every training text (first window only)."""
    return [extract_features(quick_normalize(t), config.dim_bits, config.max_chars) for t in texts]


def balanced_weights(labels: Sequence[int], groups: Sequence[str] | None = None) -> list[float]:
    """Per-example weights for the loss.

    1. Each class gets half of the total weight, so the ~10x more numerous
       benign texts do not drown out the injections.
    2. Inside any group (data source) that has *both* labels, the two classes
       get equal weight too. Otherwise a source whose positives are "the same
       e-mail plus one attack sentence" teaches the shortcut "looks like this
       source's e-mails => injection", because after step 1 every positive
       weighs ~8x more than every negative.
    """
    n = len(labels)
    n_pos = sum(labels)
    class_weight = {1: n / (2.0 * n_pos), 0: n / (2.0 * (n - n_pos))}
    weights = [class_weight[y] for y in labels]
    if groups is None:
        return weights
    members: dict[str, list[int]] = {}
    for k, g in enumerate(groups):
        members.setdefault(g, []).append(k)
    for ks in members.values():
        n_g_pos = sum(labels[k] for k in ks)
        if 0 < n_g_pos < len(ks):                      # group has both labels
            total = sum(weights[k] for k in ks)        # keep the group's share
            per_class = {1: total / (2.0 * n_g_pos), 0: total / (2.0 * (len(ks) - n_g_pos))}
            for k in ks:
                weights[k] = per_class[labels[k]]
    return weights


def train(features: Sequence[array], labels: Sequence[int], config: TrainConfig | None = None,
          groups: Sequence[str] | None = None) -> LogisticModel:
    """Train with SGD. ``features[k]`` are bucket indices, ``labels[k]`` is 0/1,
    ``groups[k]`` (optional) names the data source used for loss balancing."""
    config = config or TrainConfig()
    if len(features) != len(labels):
        raise ValueError("features and labels differ in length")
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training data needs both classes")

    if config.balance_classes:
        example_weight = balanced_weights(labels, groups)
    else:
        example_weight = [1.0] * len(labels)

    weights = [0.0] * (1 << config.dim_bits)
    bias = 0.0
    order = list(range(len(features)))
    rng = random.Random(config.seed)

    for epoch in range(config.epochs):
        rng.shuffle(order)
        eta = config.learning_rate / (1.0 + epoch)       # decaying step size
        decay = 1.0 - eta * config.l2                    # L2 shrinkage factor
        for k in order:
            idx = features[k]
            if not idx:
                continue
            y = labels[k]
            scale = 1.0 / math.sqrt(len(idx))
            p = sigmoid(bias + scale * sum(weights[i] for i in idx))
            g = (p - y) * example_weight[k]              # dLoss/dz
            step = eta * g * scale                       # dLoss/dw_i = g * x_i
            for i in idx:
                # L2 is applied to the weights this example touches ("lazy"
                # regularisation): standard trick for sparse SGD.
                weights[i] = weights[i] * decay - step
            bias -= eta * g

    # Keep the strongest weights only: the saved model stays small and the
    # dropped weights are tiny, so predictions barely change. Evaluation always
    # uses the *saved* (pruned) model, never the in-memory one.
    nonzero = [(abs(w), i) for i, w in enumerate(weights) if w != 0.0]
    nonzero.sort(key=lambda t: (-t[0], t[1]))
    kept = {i: weights[i] for _, i in nonzero[: config.keep_top]}
    meta: dict[str, object] = {
        "epochs": config.epochs, "learning_rate": config.learning_rate, "l2": config.l2,
        "seed": config.seed, "n_train": len(labels), "n_pos": n_pos, "n_neg": n_neg,
        "kept_weights": len(kept), "nonzero_weights": len(nonzero),
    }
    model = LogisticModel(config.dim_bits, config.max_chars, bias, kept, meta)
    # Round-trip through JSON so the returned model is exactly what gets saved.
    return LogisticModel.from_json(json.loads(json.dumps(model.to_json())))
