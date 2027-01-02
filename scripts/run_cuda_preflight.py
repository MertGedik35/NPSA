"""Run deterministic synthetic device-parity checks on a real GPU."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import subprocess
import torch
from npsa.experiments.cuda_preflight import run_preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-self-test", action="store_true")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise RuntimeError("tracked checkout must be clean")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = run_preflight(device="cpu" if args.cpu_self_test else "cuda", code_revision=revision)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
