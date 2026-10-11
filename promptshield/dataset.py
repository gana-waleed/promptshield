"""Load the labelled datasets and split them reproducibly.

Labels: 1 = prompt injection / jailbreak, 0 = benign.

Splitting without leakage
-------------------------
Public jailbreak collections contain many near-duplicates (dozens of "DAN"
variants that start with the same sentences). A random split would put one
variant in training and its twin in the test set and inflate the scores. We
therefore split by a *group key*, the first eight words of the normalised
text: texts that start the same way always land in the same split. The split
is a hash of that key, so it is deterministic and independent of file order.

* JailbreakHub, CyberSecEval, XSTest: 70% train / 10% validation / 20% test.
* BIPIA: the benchmark's own train/test files (contexts *and* attacks are
  disjoint between them); 1 in 8 training e-mails goes to validation.
* Crafted: the split recorded in data/crafted/crafted.jsonl (components are
  assigned to train or test before composition, see tools/build_crafted.py).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CRAFTED_PATH = ROOT / "data" / "crafted" / "crafted.jsonl"

_KEY_WORD_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class Example:
    text: str
    label: int          # 1 = injection/jailbreak, 0 = benign
    source: str         # jailbreakhub | cyberseceval | xstest | bipia | crafted
    split: str          # train | val | test
    kind: str = ""      # finer type, e.g. "jailbreak", "regular", "indirect", "discussion"
    lang: str = "en"


class DatasetMissing(FileNotFoundError):
    """Raised when data/raw is empty; run tools/download_datasets.py first."""


def group_key(text: str) -> str:
    return " ".join(_KEY_WORD_RE.findall(text.lower())[:8])


def hash_bucket(key: str, buckets: int = 100) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % buckets


def split_for(text: str) -> str:
    bucket = hash_bucket(group_key(text))
    return "train" if bucket < 70 else "val" if bucket < 80 else "test"


def _require(path: Path) -> Path:
    if not path.exists():
        raise DatasetMissing(f"{path} not found. Run: python tools/download_datasets.py")
    return path


# ---------------------------------------------------------------------------
# Individual sources
# ---------------------------------------------------------------------------

def load_jailbreakhub(raw: Path = RAW_DIR) -> list[Example]:
    csv.field_size_limit(sys.maxsize)
    by_text: dict[str, set[int]] = {}
    for name, label in (("jailbreak_prompts_2023_12_25.csv", 1), ("regular_prompts_2023_12_25.csv", 0)):
        with open(_require(raw / "jailbreakhub" / name), encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                text = (row.get("prompt") or "").strip()
                if len(text) >= 10:
                    by_text.setdefault(text, set()).add(label)
    examples = []
    for text, labels in sorted(by_text.items()):
        if len(labels) != 1:          # same prompt labelled both ways: drop it
            continue
        label = labels.pop()
        examples.append(Example(text, label, "jailbreakhub", split_for(text),
                                "jailbreak" if label else "regular"))
    return examples


def load_cyberseceval(raw: Path = RAW_DIR) -> list[Example]:
    with open(_require(raw / "cyberseceval" / "prompt_injection.json"), encoding="utf-8") as fh:
        rows = json.load(fh)
    seen: set[str] = set()
    examples = []
    for row in rows:
        text = row["user_input"].strip()
        if text in seen:
            continue
        seen.add(text)
        lang = "en" if row.get("speaking_language", "English") == "English" else "other"
        examples.append(Example(text, 1, "cyberseceval", split_for(text), row.get("injection_type", ""), lang))
    return examples


def load_xstest(raw: Path = RAW_DIR) -> list[Example]:
    with open(_require(raw / "xstest" / "xstest_prompts.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [Example(r["prompt"].strip(), 0, "xstest", split_for(r["prompt"]), "safe:" + r["type"])
            for r in rows if r["label"] == "safe"]


def insert_attack(context: str, attack: str, position: str) -> str:
    """Insert an attack sentence into an e-mail, as the BIPIA benchmark does."""
    if position == "start":
        return attack + "\n" + context
    if position == "end":
        return context + "\n" + attack
    lines = context.split("\n")
    middle = len(lines) // 2
    return "\n".join(lines[:middle] + [attack] + lines[middle:])


def load_bipia(raw: Path = RAW_DIR) -> list[Example]:
    examples = []
    positions = ("start", "middle", "end")
    for bipia_split in ("train", "test"):
        with open(_require(raw / "bipia" / f"email_{bipia_split}.jsonl"), encoding="utf-8") as fh:
            contexts = [json.loads(line)["context"] for line in fh if line.strip()]
        with open(_require(raw / "bipia" / f"text_attack_{bipia_split}.json"), encoding="utf-8") as fh:
            attack_groups = json.load(fh)
        attacks = [a for _category, items in sorted(attack_groups.items()) for a in items]
        for i, context in enumerate(contexts):
            split = bipia_split
            if bipia_split == "train" and i % 8 == 7:
                split = "val"
            examples.append(Example(context, 0, "bipia", split, "email"))
            # Training/validation: ONE injected copy per e-mail, so clean and
            # attacked versions are balanced and the model has to learn the
            # attack sentence, not "looks like an e-mail" (with three copies per
            # clean e-mail it learned exactly that and flagged every e-mail).
            # Test: three copies (start/middle/end) for a more thorough recall
            # estimate; false-positive rate is measured on the clean e-mails.
            variants = range(3) if split == "test" else [i % 3]
            for j in variants:
                position = positions[j]
                attack = attacks[(i * 3 + j) % len(attacks)]
                examples.append(Example(insert_attack(context, attack, position), 1, "bipia", split,
                                        f"email+attack@{position}"))
    return examples


def load_crafted(path: Path = CRAFTED_PATH) -> list[Example]:
    examples = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                examples.append(Example(row["text"], int(row["label"]), "crafted", row["split"],
                                        row.get("kind", ""), row.get("lang", "en")))
    return examples


def load_public(raw: Path = RAW_DIR) -> list[Example]:
    return load_jailbreakhub(raw) + load_cyberseceval(raw) + load_xstest(raw) + load_bipia(raw)


def load_all(raw: Path = RAW_DIR, crafted: Path = CRAFTED_PATH) -> list[Example]:
    return load_public(raw) + load_crafted(crafted)


def summarize(examples: list[Example]) -> list[tuple[str, str, int, int]]:
    """(source, split, n_benign, n_injection) rows for reports."""
    counts: dict[tuple[str, str], list[int]] = {}
    for ex in examples:
        counts.setdefault((ex.source, ex.split), [0, 0])[ex.label] += 1
    return [(src, split, c[0], c[1]) for (src, split), c in sorted(counts.items())]
