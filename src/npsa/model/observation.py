"""Optional diagnostic observation hooks for IntegratedNPSA.

Disabled (``observer is None``) is the registered default path. Observers must
not mutate model mathematics, routing decisions, store publication order, or
chunk contents. Card 4 / evidence consumers live outside this module.
"""

from __future__ import annotations

from typing import Protocol

from torch import Tensor

from npsa.kia.store import StoreSnapshot


class BlockEvidenceObserver(Protocol):
    """Minimal optional observer for prepare / encode / publish events."""

    def observe_prepare(
        self,
        *,
        session_id: str,
        encoder_version: str,
        block_index: int,
        chunk_id: int,
        snapshot: StoreSnapshot,
        shortlist_ids: tuple[int, ...],
    ) -> None: ...

    def observe_encode(
        self,
        *,
        session_id: str,
        encoder_version: str,
        block_index: int,
        chunk_id: int,
        selected_chunk_ids: tuple[int, ...],
        encode_input: Tensor,
        pre_fusion_hidden: Tensor,
        fused_hidden: Tensor,
    ) -> None: ...

    def observe_publish(
        self,
        *,
        session_id: str,
        encoder_version: str,
        block_index: int,
        chunk_id: int,
        published: StoreSnapshot,
    ) -> None: ...
