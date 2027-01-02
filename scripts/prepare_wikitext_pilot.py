"""Download pinned public WikiText files (optional), verify and prepare a no-GO proposal."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request

import torch

from npsa.experiments.wikitext import REVISION, SPLIT_FILES
from npsa.experiments.wikitext_pilot import PilotSettings, prepare_proposal


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in SPLIT_FILES:
        filename = f"{name}-00000-of-00001.parquet"
        path = directory / filename
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"existing file hash mismatch: {filename}; refusing overwrite")
            continue
        url = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
               f"{REVISION}/wikitext-2-raw-v1/{filename}")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
            staging = Path(temp.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response, staging.open("wb") as target:
                count = 0
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(block)
                    if count > 100 * 1024 * 1024:
                        raise ValueError("download exceeds 100 MiB file cap")
                    target.write(block)
            if digest(staging) != expected:
                raise ValueError(f"download hash mismatch: {filename}")
            os.link(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--context-bytes", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                               text=True).strip():
        raise RuntimeError("tracked checkout must be clean")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.download:
        download(args.directory)
    proposal = prepare_proposal(args.directory, code_revision=revision,
                                settings=PilotSettings(context_bytes=args.context_bytes,
                                                       max_steps=args.max_steps))
    print(json.dumps(proposal, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
