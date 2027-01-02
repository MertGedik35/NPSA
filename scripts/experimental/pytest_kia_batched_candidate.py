"""Explicit opt-in candidate regression plugin; do not use for reference CI."""
from npsa.kia.store import StoreSnapshot
from kia_batched_validation import batched_validate_coherence

def pytest_configure(config):
    StoreSnapshot.validate_coherence = batched_validate_coherence
