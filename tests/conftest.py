from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def deterministic_torch() -> None:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def pytest_sessionstart(session: pytest.Session) -> None:
    torch.set_num_threads(1)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assign descriptive component markers without changing test identities."""
    for item in items:
        name = item.path.stem
        if name.startswith("test_mreh_isolation_"):
            group = "experiment_infrastructure"
        elif name.startswith("test_mreh_"):
            group = "relational_refinement"
        elif name.startswith("test_kia_"):
            group = "selective_memory"
        elif name.startswith("test_integrated_"):
            group = "integration"
        elif name in {"test_causality", "test_dendrite", "test_gradients",
                      "test_memory", "test_scan", "test_stability"}:
            group = "core_mechanisms"
        else:
            continue
        item.add_marker(group)
