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


def fixed_state_probe():
    """Compare forward computation using a synthetic, exactly representable state.

    This is not a registered initialization, training run, or outcome evaluation.
    State bytes are round-tripped locally; matching hashes across jobs are required
    before interpreting output differences.
    """
    import io

    model = build_registered_reference(101)
    with torch.no_grad():
        for index, (name, parameter) in enumerate(sorted(model.named_parameters())):
            # Preserve non-trainable parameters and all model buffers.
            if not parameter.requires_grad:
                continue
            values = (torch.arange(parameter.numel(), dtype=torch.int64)
                      + 17 * index) % 127 - 63
            parameter.copy_(values.reshape(parameter.shape).to(parameter.dtype) / 256)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = build_registered_reference(101)
    restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    assert fingerprint_model(model) == fingerprint_model(restored)
    restored.eval()
    tokens = torch.arange(24, dtype=torch.int64).reshape(1, 24)
    with torch.no_grad():
        output = restored(tokens, encoder_version="fixed-state-diagnostic-v1",
                          session_ids=("fixed-state-diagnostic",))
    tensors = {
        "logits": output.logits,
        "unfused_logits": output.unfused_logits,
        "pre_fusion_hidden": output.pre_fusion_hidden,
        "fused_hidden": output.fused_hidden,
        **{f"stage_{i}": v for i, v in enumerate(output.stage_hidden)},
        **{f"graph_{k}": v for k, v in output.graph_states.items()},
    }
    result = {}
    for name, tensor in sorted(tensors.items()):
        value = tensor.detach().cpu().contiguous()
        if not torch.isfinite(value).all():
            raise RuntimeError(f"Nonfinite diagnostic output: {name}")
        result[name] = {
            "shape": list(value.shape),
            "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
            "values_hex": [float(x).hex() for x in value.flatten().tolist()],
        }
    return {
        "state_sha256": fingerprint_model(restored).state_sha256,
        "configuration_sha256": fingerprint_model(restored).configuration_sha256,
        "tokens": tokens.tolist(),
        "outputs": result,
    }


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
        "fixed_state_probe": fixed_state_probe(),
        "torch_build_config": torch.__config__.show(),
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
