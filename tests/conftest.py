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
