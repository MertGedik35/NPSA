"""Explicit opt-in full combined candidate regression."""
from kia_exact_read_candidate import candidate_scope

def pytest_configure(config):
    config._kia_candidate_scope = candidate_scope()
    config._kia_candidate_scope.__enter__()

def pytest_unconfigure(config):
    config._kia_candidate_scope.__exit__(None, None, None)
