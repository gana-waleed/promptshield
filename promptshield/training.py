"""Train the classifier on the training split and save it as JSON.

``python -m promptshield train`` calls :func:`train_and_save`. Only examples
whose split is "train" are used; "val" is reported here as a sanity check and
"test" is touched only by :mod:`promptshield.evaluation`.
"""

from __future__ import annotations

import time
from pathlib import Path

from .classifier import DEFAULT_MODEL_PATH, LogisticModel, TrainConfig, featurize, train
from .dataset import CRAFTED_PATH, RAW_DIR, Example, load_all, summarize


def binary_metrics(labels: list[int], predictions: list[int]) -> dict[str, float]:
    tp = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr}


def train_on(examples: list[Example], config: TrainConfig | None = None) -> LogisticModel:
    config = config or TrainConfig()
    train_set = [ex for ex in examples if ex.split == "train"]
    features = featurize((ex.text for ex in train_set), config)
    return train(features, [ex.label for ex in train_set], config, groups=[ex.source for ex in train_set])


def train_and_save(out: Path = DEFAULT_MODEL_PATH, raw: Path = RAW_DIR, crafted: Path = CRAFTED_PATH,
                   config: TrainConfig | None = None, log=print) -> LogisticModel:
    examples = load_all(raw, crafted)
    log("Training data (source, split, benign, injection):")
    for source, split, n0, n1 in summarize(examples):
        if split == "train":
            log(f"  {source:<13} {split:<5} benign={n0:<6} injection={n1}")
    started = time.perf_counter()
    model = train_on(examples, config)
    log(f"Trained in {time.perf_counter() - started:.1f} s; kept {len(model.weights):,} of "
        f"{model.meta['nonzero_weights']:,} non-zero weights")
    model.save(out)
    log(f"Saved model to {out} ({Path(out).stat().st_size / 1024:.0f} KiB)")

    val = [ex for ex in examples if ex.split == "val"]
    preds = [int(model.predict_proba(ex.text) >= 0.5) for ex in val]
    m = binary_metrics([ex.label for ex in val], preds)
    log(f"Validation (classifier alone, p>=0.5): precision={m['precision']:.3f} recall={m['recall']:.3f} "
        f"f1={m['f1']:.3f} fpr={m['fpr']:.3f} (n={len(val)})")
    return model
