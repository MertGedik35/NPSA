"""Explicit opt-in grouped candidate regression."""
from kia_grouped_read_candidate import grouped_scope
def pytest_configure(config):
    config._kia_grouped_scope = grouped_scope()
    config._kia_grouped_scope.__enter__()
def pytest_unconfigure(config):
    config._kia_grouped_scope.__exit__(None, None, None)
