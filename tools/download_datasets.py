#!/usr/bin/env python3
"""Download the public datasets listed in data/sources.json.

* Every URL is pinned to a commit hash, so the bytes never change under us.
* Every file is checked against its recorded SHA-256 before it is kept; a
  mismatch aborts (supply-chain hygiene: we train on exactly what we audited).
* Files land in data/raw/ (git-ignored). Nothing is executed from them; they
  are parsed as CSV/JSON only.

Usage:  python tools/download_datasets.py [--force]
Only the standard library is used (urllib honours HTTPS_PROXY if set).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "sources.json"
RAW_DIR = ROOT / "data" / "raw"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_url(repo: str, commit: str, path: str) -> str:
    owner_repo = repo.removeprefix("https://github.com/")
    return f"https://raw.githubusercontent.com/{owner_repo}/{commit}/{path}"


def download(url: str, dest: Path, expected_sha: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    actual = sha256_of(tmp)
    if actual != expected_sha:
        tmp.unlink()
        raise RuntimeError(f"SHA-256 mismatch for {url}\n  expected {expected_sha}\n  got      {actual}")
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    datasets = {d["id"]: d for d in manifest["datasets"]}
    for entry in manifest["files"]:
        meta = datasets[entry["dataset"]]
        dest = RAW_DIR / entry["local"]
        if dest.exists() and not args.force and sha256_of(dest) == entry["sha256"]:
            print(f"ok      {entry['local']} (already present, hash verified)")
            continue
        url = raw_url(meta["repo"], meta["commit"], entry["path"])
        print(f"fetch   {url}")
        download(url, dest, entry["sha256"])
        print(f"saved   {entry['local']} ({entry['bytes']:,} bytes, sha256 verified)")
    print(f"\nAll files in {RAW_DIR.relative_to(ROOT)}/. Licences: "
          + ", ".join(f"{d['id']}={d['license'].split(' ')[0]}" for d in manifest["datasets"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
