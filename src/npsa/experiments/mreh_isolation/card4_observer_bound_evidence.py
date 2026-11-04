"""Observer-bound provisional Card 4 evidence from IntegratedNPSA events.

Quarantine rules
----------------
* Uses the provisional Card 4 writer; does **not** activate ``0.1.4-draft``.
* Positive ``pass`` requires ``synthetic_fixture=True``.
* Does not mutate WP5 ``CorrectnessEvidence`` production firewalls.
* Does not retain live mutable tensor aliases in sealed evidence.
* Arm / model-state identities remain optional; absent authoritative identity is
  reported as missing rather than invented.
* Encode-source evidence records the observed tensor identity passed to
  ``encode_completed_block``; it does not rewrite model mathematics.

Not MREH mechanism benefit. Not a production PASS authorization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from torch import Tensor

from npsa.kia.store import StoreSnapshot
from npsa.model.observation import BlockEvidenceObserver

from .card4_provisional_evidence import (
    CARD4_GATE,
    Card4BlockAttestation,
    Card4EvidenceState,
    Card4ProvisionalEvidence,
    aggregate_card4_states,
    assert_no_current_or_future_ids,
    attest_prepare_snapshot,
    build_block_attestation_after_publish,
    build_card4_provisional_evidence,
    freeze_jsonish,
    missing_card4_provisional_evidence,
    refuse_correctness_evidence_production_pass_injection,
    reject_production_card4_pass,
)
from .schema import ContractValidationError
from .serialization import canonical_json_bytes, sha256_hex
from .validation import DatasetValidationError

_OBSERVE_ERRORS = (
    ContractValidationError,
    DatasetValidationError,
    TypeError,
    ValueError,
    KeyError,
)


def _tensor_observation_digest(tensor: Tensor) -> str:
    """Digest a detached CPU clone; does not retain the live alias."""

    cloned = tensor.detach().to("cpu").contiguous().clone()
    header = {
        "dtype": str(cloned.dtype),
        "shape": list(cloned.shape),
        "sha256": sha256_hex(cloned.numpy().tobytes()),
    }
    return sha256_hex(canonical_json_bytes(header))


@dataclass
class _PrepareObservation:
    session_id: str
    encoder_version: str
    block_index: int
    chunk_id: int
    prepare_store_version: int
    shortlist_ids: tuple[int, ...]
    prepare_snapshot_payload: dict[str, Any]
    prepare_snapshot_payload_sha256: str
    exact_record_content_hashes: tuple[str, ...]
    prepare_chunk_ids: tuple[int, ...]


@dataclass
class _EncodeObservation:
    session_id: str
    encoder_version: str
    block_index: int
    chunk_id: int
    selected_chunk_ids: tuple[int, ...]
    encode_source: str
    encode_input_tensor_id: int
    pre_fusion_tensor_id: int
    fused_tensor_id: int
    encode_input_is_pre_fusion: bool
    encode_input_is_not_fused: bool
    encode_input_digest: str


@dataclass
class _PublishObservation:
    session_id: str
    encoder_version: str
    block_index: int
    chunk_id: int
    published_store_version: int


@dataclass
class ObservedBlockBundle:
    prepare: _PrepareObservation
    encode: _EncodeObservation | None = None
    publish: _PublishObservation | None = None
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class Card4IntegratedEvidenceObserver:
    """Collects prepare/encode/publish events and materializes Card 4 evidence."""

    routing_block_size: int
    synthetic_fixture: bool = True
    arm: str | None = None
    paired_run_seed: int | None = None
    model_state_sha256: str | None = None
    study_id: str | None = None
    _bundles: dict[tuple[str, int], ObservedBlockBundle] = field(
        default_factory=dict, init=False, repr=False
    )
    _session_ids: set[str] = field(default_factory=set, init=False, repr=False)
    _encoder_versions: set[str] = field(default_factory=set, init=False, repr=False)
    _global_failures: list[str] = field(default_factory=list, init=False, repr=False)

    def observe_prepare(
        self,
        *,
        session_id: str,
        encoder_version: str,
        block_index: int,
        chunk_id: int,
        snapshot: StoreSnapshot,
        shortlist_ids: tuple[int, ...],
    ) -> None:
        self._session_ids.add(session_id)
        self._encoder_versions.add(encoder_version)
        key = (session_id, block_index)
        if key in self._bundles:
            self._global_failures.append(
                f"duplicate prepare observation for session={session_id} block={block_index}"
            )
            return
        try:
            assert_no_current_or_future_ids(shortlist_ids, block_index=block_index)
            payload, digest, hashes = attest_prepare_snapshot(
                snapshot,
                block_index=block_index,
                expected_session_id=session_id,
                expected_encoder_version=encoder_version,
                routing_block_size=self.routing_block_size,
                shortlist_ids=shortlist_ids,
                selected_chunk_ids=(),
            )
            prepare = _PrepareObservation(
                session_id=session_id,
                encoder_version=encoder_version,
                block_index=block_index,
                chunk_id=chunk_id,
                prepare_store_version=int(snapshot.root.store_version),
                shortlist_ids=tuple(shortlist_ids),
                prepare_snapshot_payload=freeze_jsonish(payload),
                prepare_snapshot_payload_sha256=digest,
                exact_record_content_hashes=hashes,
                prepare_chunk_ids=tuple(int(v) for v in payload["chunk_ids"]),
            )
            self._bundles[key] = ObservedBlockBundle(prepare=prepare)
        except _OBSERVE_ERRORS as error:
            self._global_failures.append(
                f"prepare observation failed session={session_id} block={block_index}: {error}"
            )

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
    ) -> None:
        key = (session_id, block_index)
        bundle = self._bundles.get(key)
        if bundle is None:
            self._global_failures.append(
                f"encode observed without prepare session={session_id} block={block_index}"
            )
            return
        try:
            assert_no_current_or_future_ids(
                selected_chunk_ids, block_index=block_index
            )
            input_id = id(encode_input)
            pre_fusion_id = id(pre_fusion_hidden)
            fused_id = id(fused_hidden)
            is_pre_fusion = input_id == pre_fusion_id
            is_not_fused = input_id != fused_id
            encode_source = (
                "pre_fusion" if is_pre_fusion and is_not_fused else "unbound_encode_input"
            )
            if not is_pre_fusion:
                bundle.failure_reasons.append(
                    "encode_input tensor identity does not match pre_fusion_hidden"
                )
            if not is_not_fused:
                bundle.failure_reasons.append(
                    "encode_input tensor identity matches fused_hidden"
                )
            if session_id != bundle.prepare.session_id:
                bundle.failure_reasons.append("encode session_id disagrees with prepare")
            if encoder_version != bundle.prepare.encoder_version:
                bundle.failure_reasons.append(
                    "encode encoder_version disagrees with prepare"
                )
            bundle.encode = _EncodeObservation(
                session_id=session_id,
                encoder_version=encoder_version,
                block_index=block_index,
                chunk_id=chunk_id,
                selected_chunk_ids=tuple(selected_chunk_ids),
                encode_source=encode_source,
                encode_input_tensor_id=input_id,
                pre_fusion_tensor_id=pre_fusion_id,
                fused_tensor_id=fused_id,
                encode_input_is_pre_fusion=is_pre_fusion,
                encode_input_is_not_fused=is_not_fused,
                encode_input_digest=_tensor_observation_digest(encode_input),
            )
        except _OBSERVE_ERRORS as error:
            bundle.failure_reasons.append(f"encode observation failed: {error}")

    def observe_publish(
        self,
        *,
        session_id: str,
        encoder_version: str,
        block_index: int,
        chunk_id: int,
        published: StoreSnapshot,
    ) -> None:
        key = (session_id, block_index)
        bundle = self._bundles.get(key)
        if bundle is None:
            self._global_failures.append(
                f"publish observed without prepare session={session_id} block={block_index}"
            )
            return
        try:
            root = published.root
            if root.session_id != session_id:
                bundle.failure_reasons.append(
                    "published session_id disagrees with observe_publish session_id"
                )
            if root.encoder_version != encoder_version:
                bundle.failure_reasons.append(
                    "published encoder_version disagrees with observe_publish"
                )
            if session_id != bundle.prepare.session_id:
                bundle.failure_reasons.append(
                    "publish session_id disagrees with prepare"
                )
            if encoder_version != bundle.prepare.encoder_version:
                bundle.failure_reasons.append(
                    "publish encoder_version disagrees with prepare"
                )
            published_version = int(root.store_version)
            if published_version != block_index + 1:
                bundle.failure_reasons.append(
                    "published store version is not block_index + 1"
                )
            if published_version != bundle.prepare.prepare_store_version + 1:
                bundle.failure_reasons.append(
                    "published store version did not advance prepare version by one"
                )
            bundle.publish = _PublishObservation(
                session_id=session_id,
                encoder_version=encoder_version,
                block_index=block_index,
                chunk_id=chunk_id,
                published_store_version=published_version,
            )
        except _OBSERVE_ERRORS as error:
            bundle.failure_reasons.append(f"publish observation failed: {error}")

    def observed_encode_records(self) -> tuple[dict[str, Any], ...]:
        records: list[dict[str, Any]] = []
        for bundle in self._bundles.values():
            if bundle.encode is None:
                continue
            records.append(
                {
                    "block_index": bundle.encode.block_index,
                    "encode_input_digest": bundle.encode.encode_input_digest,
                    "encode_input_is_not_fused": bundle.encode.encode_input_is_not_fused,
                    "encode_input_is_pre_fusion": bundle.encode.encode_input_is_pre_fusion,
                    "encode_input_tensor_id": bundle.encode.encode_input_tensor_id,
                    "encode_source": bundle.encode.encode_source,
                    "fused_tensor_id": bundle.encode.fused_tensor_id,
                    "pre_fusion_tensor_id": bundle.encode.pre_fusion_tensor_id,
                    "selected_chunk_ids": list(bundle.encode.selected_chunk_ids),
                    "session_id": bundle.encode.session_id,
                }
            )
        return tuple(records)

    def materialize_provisional_evidence(self) -> Card4ProvisionalEvidence:
        """Build Card 4 evidence strictly from observed events."""

        if len(self._session_ids) != 1 or len(self._encoder_versions) != 1:
            if not self._session_ids:
                return missing_card4_provisional_evidence(
                    synthetic_fixture=self.synthetic_fixture
                )
            return build_card4_provisional_evidence(
                state=Card4EvidenceState.FAIL,
                synthetic_fixture=self.synthetic_fixture,
                session_id=sorted(self._session_ids)[0],
                encoder_version=sorted(self._encoder_versions or {"unspecified"})[0],
                failure_reasons=(
                    "observer recorded multiple session or encoder identities",
                    *self._global_failures,
                ),
                arm=self.arm,
                paired_run_seed=self.paired_run_seed,
                model_state_sha256=self.model_state_sha256,
                study_id=self.study_id,
            )

        session_id = next(iter(self._session_ids))
        encoder_version = next(iter(self._encoder_versions))
        failure_reasons = list(self._global_failures)
        blocks: list[Card4BlockAttestation] = []

        for key in sorted(self._bundles, key=lambda item: (item[0], item[1])):
            bundle = self._bundles[key]
            failure_reasons.extend(bundle.failure_reasons)
            if bundle.encode is None or bundle.publish is None:
                failure_reasons.append(
                    f"incomplete observe chain for block {bundle.prepare.block_index}"
                )
                continue
            if bundle.encode.encode_source != "pre_fusion":
                failure_reasons.append(
                    f"block {bundle.prepare.block_index} encode source was not observed pre_fusion"
                )
                continue
            try:
                # Re-check selected ids now that they are known.
                assert_no_current_or_future_ids(
                    bundle.encode.selected_chunk_ids,
                    block_index=bundle.prepare.block_index,
                )
                # Rebuild prepare attestation including observed selected ids.
                # Payload remains the sealed prepare-time copy; selected ids bind routing.
                attestation = build_block_attestation_after_publish(
                    block_index=bundle.prepare.block_index,
                    prepare_snapshot_payload=bundle.prepare.prepare_snapshot_payload,
                    prepare_snapshot_payload_sha256=(
                        bundle.prepare.prepare_snapshot_payload_sha256
                    ),
                    prepare_chunk_ids=bundle.prepare.prepare_chunk_ids,
                    shortlist_ids=bundle.prepare.shortlist_ids,
                    selected_chunk_ids=bundle.encode.selected_chunk_ids,
                    exact_record_content_hashes=(
                        bundle.prepare.exact_record_content_hashes
                    ),
                    published_store_version=bundle.publish.published_store_version,
                    encode_source=bundle.encode.encode_source,
                )
                blocks.append(attestation)
            except _OBSERVE_ERRORS as error:
                failure_reasons.append(
                    f"attestation build failed for block {bundle.prepare.block_index}: {error}"
                )

        if failure_reasons:
            evidence = build_card4_provisional_evidence(
                state=Card4EvidenceState.FAIL,
                synthetic_fixture=self.synthetic_fixture,
                session_id=session_id,
                encoder_version=encoder_version,
                blocks=tuple(blocks),
                failure_reasons=tuple(failure_reasons),
                arm=self.arm,
                paired_run_seed=self.paired_run_seed,
                model_state_sha256=self.model_state_sha256,
                study_id=self.study_id,
            )
            reject_production_card4_pass(evidence)
            return evidence

        if not blocks:
            return missing_card4_provisional_evidence(
                session_id=session_id,
                encoder_version=encoder_version,
                synthetic_fixture=self.synthetic_fixture,
            )

        if not self.synthetic_fixture:
            # Production PASS remains unavailable even with complete observations.
            evidence = build_card4_provisional_evidence(
                state=Card4EvidenceState.FAIL,
                synthetic_fixture=False,
                session_id=session_id,
                encoder_version=encoder_version,
                blocks=tuple(blocks),
                failure_reasons=(
                    "production Card 4 PASS unavailable under observer-bound writer",
                ),
                arm=self.arm,
                paired_run_seed=self.paired_run_seed,
                model_state_sha256=self.model_state_sha256,
                study_id=self.study_id,
            )
            reject_production_card4_pass(evidence)
            return evidence

        evidence = build_card4_provisional_evidence(
            state=Card4EvidenceState.PASS,
            synthetic_fixture=True,
            session_id=session_id,
            encoder_version=encoder_version,
            blocks=tuple(blocks),
            arm=self.arm,
            paired_run_seed=self.paired_run_seed,
            model_state_sha256=self.model_state_sha256,
            study_id=self.study_id,
        )
        reject_production_card4_pass(evidence)
        return evidence


def assert_observer_matches_session_trace(
    *,
    observer: Card4IntegratedEvidenceObserver,
    session_id: str,
    snapshot_versions: Sequence[int],
    published_versions: Sequence[int],
) -> None:
    """Fail closed if observed publish/prepare disagree with session trace claims."""

    for block_index, (snap_v, pub_v) in enumerate(
        zip(snapshot_versions, published_versions, strict=True)
    ):
        bundle = observer._bundles.get((session_id, block_index))
        if bundle is None or bundle.publish is None:
            raise ContractValidationError(
                "observer missing block required by session trace"
            )
        if bundle.prepare.prepare_store_version != int(snap_v):
            raise ContractValidationError(
                "observed prepare store version disagrees with session trace"
            )
        if bundle.publish.published_store_version != int(pub_v):
            raise ContractValidationError(
                "observed publish store version disagrees with session trace"
            )


def _protocol_check(observer: Card4IntegratedEvidenceObserver) -> BlockEvidenceObserver:
    return observer


__all__ = [
    "CARD4_GATE",
    "Card4IntegratedEvidenceObserver",
    "aggregate_card4_states",
    "assert_observer_matches_session_trace",
    "refuse_correctness_evidence_production_pass_injection",
    "reject_production_card4_pass",
]
