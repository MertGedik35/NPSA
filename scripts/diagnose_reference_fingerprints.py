"""Read-only diagnostics for the registered reference initialization."""

import hashlib
import json
import platform

import numpy as np
import torch

from npsa.experiments.mreh_isolation import build_registered_reference, fingerprint_model


def main():
    model = build_registered_reference(101)
    fingerprint = fingerprint_model(model)
    tensors = {}
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        tensors[name] = {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    print(json.dumps({
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "state_sha256": fingerprint.state_sha256,
        "configuration_sha256": fingerprint.configuration_sha256,
        "tensors": tensors,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
