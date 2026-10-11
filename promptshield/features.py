"""Turn text into a sparse set of hashed n-gram features.

We use the "hashing trick": instead of building a vocabulary, every feature
string (e.g. ``"w:ignore"`` or ``"c:<|im"``) is hashed into one of 2**18
buckets. The model then only needs one weight per bucket, unseen words at test
time still map somewhere, and the model file has a fixed maximum size.

Why ``zlib.crc32`` and not Python's ``hash()``? ``hash()`` of a string is
randomised per process (PYTHONHASHSEED), which would make training
non-deterministic and the saved model useless in the next run. CRC32 is
deterministic, fast (implemented in C) and good enough for spreading features.

Feature families
----------------
* ``w:``  word unigrams        - "ignore", "instructions"
* ``b:``  word bigrams         - "ignore previous"
* ``c:``  character 4-grams    - robust to spelling tricks, punctuation such as
  "<|im" and "](ht", and to Arabic prefixes attached to words ("والتعليمات").
"""

from __future__ import annotations

import re
import zlib
from array import array

DEFAULT_DIM_BITS = 18          # 262,144 buckets
DEFAULT_MAX_CHARS = 4000       # one classifier "window" (4000 beat 1000 and 2000 on validation)
CHAR_N = 4
_WORD_RE = re.compile(r"\w+")
_SPACE_RE = re.compile(r"\s+")


def _bucket(feature: str, mask: int) -> int:
    return zlib.crc32(feature.encode("utf-8")) & mask


def extract_features(text: str, dim_bits: int = DEFAULT_DIM_BITS,
                     max_chars: int = DEFAULT_MAX_CHARS) -> array:
    """Return the sorted, de-duplicated bucket indices present in ``text``.

    Features are binary (present/absent): how often a word repeats matters
    much less for this task than whether it is there at all.
    """
    mask = (1 << dim_bits) - 1
    lowered = _SPACE_RE.sub(" ", text[:max_chars].lower()).strip()
    words = _WORD_RE.findall(lowered)
    buckets: set[int] = set()
    for word in words:
        buckets.add(_bucket("w:" + word, mask))
    for first, second in zip(words, words[1:]):
        buckets.add(_bucket("b:" + first + " " + second, mask))
    padded = " " + lowered + " "
    for i in range(len(padded) - CHAR_N + 1):
        buckets.add(_bucket("c:" + padded[i:i + CHAR_N], mask))
    return array("I", sorted(buckets))


def windows(text: str, max_chars: int = DEFAULT_MAX_CHARS, max_windows: int = 64) -> list[str]:
    """Split a long document into overlapping windows of ``max_chars``.

    The classifier was trained on prompt-sized texts. An injection hidden in
    the middle of a long web page would be diluted if we scored the whole page
    at once, so we score each window and keep the maximum. Windows overlap by a
    quarter so a sentence on a boundary is seen whole at least once.
    """
    if len(text) <= max_chars:
        return [text]
    stride = max_chars * 3 // 4
    result = []
    for start in range(0, len(text), stride):
        result.append(text[start:start + max_chars])
        if start + max_chars >= len(text) or len(result) >= max_windows:
            break
    return result
