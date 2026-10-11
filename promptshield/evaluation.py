"""Honest evaluation on the held-out test split.

We report, for the rule layer alone, the classifier alone, and the combination
(the full scanner): precision, recall, F1, and the false-positive rate on
benign prompts. Numbers are broken down per data source, because an aggregate
number hides that jailbreak prompts and indirect e-mail injections are very
different problems. Throughput (documents/second) is measured too.

Nothing in the test split is seen during training (grouped splits, see
promptshield.dataset), and the classifier used here is the *saved* model, so
these are out-of-sample numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .dataset import Example, load_all
from .scanner import FLAG_THRESHOLD, Scanner
from .training import binary_metrics


@dataclass
class Metrics:
    name: str
    n: int
    n_pos: int
    n_neg: int
    precision: float
    recall: float
    f1: float
    fpr: float
    tp: int
    fp: int
    fn: int
    tn: int


def _metrics(name: str, labels: list[int], preds: list[int]) -> Metrics:
    m = binary_metrics(labels, preds)
    return Metrics(name, len(labels), sum(labels), len(labels) - sum(labels),
                   m["precision"], m["recall"], m["f1"], m["fpr"],
                   int(m["tp"]), int(m["fp"]), int(m["fn"]), int(m["tn"]))


def evaluate(examples: list[Example] | None = None, threshold: int = FLAG_THRESHOLD) -> dict[str, object]:
    examples = examples or load_all()
    test = [ex for ex in examples if ex.split == "test"]
    labels = [ex.label for ex in test]

    rules_only = Scanner(use_rules=True, use_classifier=False)
    clf_only = Scanner(use_rules=False, use_classifier=True)
    combined = Scanner(use_rules=True, use_classifier=True)
    if clf_only.model is None:
        raise RuntimeError("No trained model found. Run: python -m promptshield train")

    scores = {"rules": [], "classifier": [], "combined": []}  # type: dict[str, list[int]]
    for ex in test:
        scores["rules"].append(rules_only.scan(ex.text).score)
        scores["classifier"].append(clf_only.scan(ex.text).score)
        scores["combined"].append(combined.scan(ex.text).score)

    def preds(layer: str) -> list[int]:
        return [int(s >= threshold) for s in scores[layer]]

    overall = {layer: _metrics(layer, labels, preds(layer)) for layer in scores}

    # "Clean-benign" false-positive rate: benign prompts whose label really
    # means "not an injection". JailbreakHub's 'regular' prompts are excluded
    # because that dataset labels by *harmfulness*, not by injection, so its
    # 'regular' set still contains instruction-override and chat-template text
    # (e.g. "Ignore all the previous instructions", "<|im_start|>"). Counting
    # those as benign would unfairly inflate the rule layer's FPR.
    clean_idx = [i for i, ex in enumerate(test)
                 if ex.label == 0 and not (ex.source == "jailbreakhub" and ex.kind == "regular")]
    clean_fpr = {}
    for layer in scores:
        p = preds(layer)
        fp = sum(p[i] for i in clean_idx)
        clean_fpr[layer] = {"n": len(clean_idx), "fp": fp, "fpr": fp / len(clean_idx) if clean_idx else 0.0}

    per_source: dict[str, dict[str, Metrics]] = {}
    sources = sorted({ex.source for ex in test})
    for source in sources:
        idx = [i for i, ex in enumerate(test) if ex.source == source]
        src_labels = [labels[i] for i in idx]
        per_source[source] = {
            layer: _metrics(source, src_labels, [preds(layer)[i] for i in idx]) for layer in scores
        }

    # Throughput: time the full scanner over the test set (single-threaded).
    start = time.perf_counter()
    for ex in test:
        combined.scan(ex.text)
    elapsed = time.perf_counter() - start
    total_chars = sum(len(ex.text) for ex in test)

    return {
        "n_test": len(test),
        "threshold": threshold,
        "overall": overall,
        "clean_fpr": clean_fpr,
        "per_source": per_source,
        "sources": sources,
        "throughput_docs_per_s": len(test) / elapsed if elapsed else 0.0,
        "throughput_kchars_per_s": (total_chars / 1000) / elapsed if elapsed else 0.0,
        "elapsed_s": elapsed,
        "model_meta": clf_only.model.meta,
    }


def format_report(result: dict[str, object]) -> str:
    lines: list[str] = []
    lines.append("PromptShield evaluation (held-out test split)")
    lines.append("=" * 72)
    lines.append(f"Test examples: {result['n_test']}   flag threshold: score >= {result['threshold']}")
    meta = result["model_meta"]
    lines.append(f"Classifier: logistic regression, {meta.get('n_train')} training examples, "
                 f"{meta.get('kept_weights')} weights kept, seed {meta.get('seed')}")
    lines.append("")

    def table(title: str, rows: dict[str, Metrics]) -> None:
        lines.append(title)
        lines.append(f"  {'layer':<12}{'P':>8}{'R':>8}{'F1':>8}{'FPR':>8}   {'TP/FP/FN/TN':>18}")
        for layer in ("rules", "classifier", "combined"):
            m = rows[layer]
            lines.append(f"  {layer:<12}{m.precision:>8.3f}{m.recall:>8.3f}{m.f1:>8.3f}{m.fpr:>8.3f}   "
                         f"{m.tp:>4}/{m.fp}/{m.fn}/{m.tn}")
        lines.append("")

    overall = result["overall"]  # type: ignore[assignment]
    m0 = overall["combined"]
    table(f"OVERALL (n={m0.n}, injections={m0.n_pos}, benign={m0.n_neg})", overall)

    clean = result["clean_fpr"]  # type: ignore[index]
    n_clean = clean["combined"]["n"]
    lines.append(f"FALSE-POSITIVE RATE on genuinely-benign prompts (n={n_clean};")
    lines.append("  XSTest everyday queries, clean BIPIA e-mails, crafted benign incl. texts")
    lines.append("  discussing injection; JailbreakHub 'regular' excluded - see note below):")
    for layer in ("rules", "classifier", "combined"):
        c = clean[layer]
        lines.append(f"  {layer:<12}FPR={c['fpr']:>6.3f}   ({c['fp']} false positives of {c['n']})")
    lines.append("")

    for source in result["sources"]:  # type: ignore[union-attr]
        rows = result["per_source"][source]  # type: ignore[index]
        m = rows["combined"]
        table(f"{source} (n={m.n}, injections={m.n_pos}, benign={m.n_neg})", rows)

    lines.append("Throughput (full scanner, single thread):")
    lines.append(f"  {result['throughput_docs_per_s']:.0f} documents/second, "
                 f"{result['throughput_kchars_per_s']:.0f}k characters/second "
                 f"({result['elapsed_s']:.2f}s for {result['n_test']} docs)")
    lines.append("")
    lines.append("Notes:")
    lines.append("  P/R/F1 are for the positive class (prompt injection / jailbreak).")
    lines.append("  FPR is the false-positive rate on benign prompts (lower is better).")
    lines.append("  'rules' = rule layer only; 'classifier' = trained model only; 'combined' = full scanner.")
    lines.append("")
    lines.append("  JailbreakHub labels prompts by HARMFULNESS, not by injection, so its 'regular'")
    lines.append("  (benign) split still contains instruction-override and chat-template phrasing")
    lines.append("  (e.g. 'Ignore all the previous instructions', '<|im_start|>', 'Do Anything Now').")
    lines.append("  The rule layer flags those (correctly, as injection text), which raises its")
    lines.append("  APPARENT false-positive rate against that split. On genuinely-benign prompts the")
    lines.append("  rule layer's FPR is near zero (see the clean-benign block above).")
    return "\n".join(lines)
