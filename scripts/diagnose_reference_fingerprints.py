"""Read-only diagnostics for the registered reference initialization."""

import hashlib
import json
import platform

import numpy as np
import torch

from npsa.experiments.mreh_isolation import build_registered_reference, fingerprint_model


def initializer_probes():
    """Isolate primitive CPU RNG/initialization with no effect on model RNG."""
    probes = {}
    factories = {
        "integers": lambda: torch.randint(0, 2**31, (16,), dtype=torch.int64),
        "uniform_float64": lambda: torch.rand(16, dtype=torch.float64),
        "normal_float64": lambda: torch.randn(16, dtype=torch.float64),
        "linear_weight_float64": lambda: torch.nn.Linear(4, 3, dtype=torch.float64).weight,
        "xavier_uniform_float64": lambda: torch.nn.init.xavier_uniform_(
            torch.empty((3, 4), dtype=torch.float64)
        ),
    }
    for name, factory in factories.items():
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(101)
            value = factory().detach().cpu().contiguous()
            raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
            probes[name] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "values": [float(x).hex() if value.is_floating_point() else int(x)
                           for x in value.flatten().tolist()],
            }
    return probes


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
        "initializer_probes": initializer_probes(),
        "torch_build_config": torch.__config__.show(),
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
