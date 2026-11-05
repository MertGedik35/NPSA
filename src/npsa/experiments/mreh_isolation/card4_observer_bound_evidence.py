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
* Event order is fail-closed: ``PREPARE → ENCODE → PUBLISH``.
* Synthetic PASS requires an explicit ``expected_block_indices`` boundary from
  the diagnostic execution. A nonempty observed-block list alone is never
  treated as complete-session proof.
* This shipped observer does not mutate live model tensors or store snapshots.
  Arbitrary third-party ``BlockEvidenceObserver`` callbacks are **not**
  automatically claimed to be noninterfering.

Not MREH mechanism benefit. Not a production PASS authorization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from torch import Tensor

from npsa.kia.store import StoreSnapshot
from npsa.model.observation import BlockEvidenceObserver

from .card4_encode_observation import (
    Card4EncodeObservation,
    build_card4_encode_observation,
    seal_encode_observations,
)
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


def _require_chunk_matches_block(*, chunk_id: int, block_index: int) -> None:
    if isinstance(chunk_id, bool) or not isinstance(chunk_id, int) or chunk_id < 0:
        raise ContractValidationError("chunk_id must be a nonnegative integer")
    if isinstance(block_index, bool) or not isinstance(block_index, int) or block_index < 0:
        raise ContractValidationError("block_index must be a nonnegative integer")
    if chunk_id != block_index:
        raise ContractValidationError(
            "chunk_id must equal block_index on the registered integrated path"
        )


@dataclass
class _PrepareObservation:
    session_id: str
    encoder_version: str
    block_index: int
    chunk_id: int
    prepare_store_version: int
    shortlist_ids: tuple[int, ...]
    prepare_snapshot_payload: Mapping[str, Any]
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
    prepare: _PrepareObservation | None = None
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

    def _note_identity(self, *, session_id: str, encoder_version: str) -> None:
        """Preserve observed identities without inventing scientific ones."""

        if isinstance(session_id, str) and session_id:
            self._session_ids.add(session_id)
        if isinstance(encoder_version, str) and encoder_version:
            self._encoder_versions.add(encoder_version)

    def _record_global_failure(
        self,
        reason: str,
        *,
        session_id: str | None = None,
        encoder_version: str | None = None,
    ) -> None:
        if session_id is not None and encoder_version is not None:
            self._note_identity(session_id=session_id, encoder_version=encoder_version)
        self._global_failures.append(reason)

    def _bundle_for(
        self, *, session_id: str, block_index: int
    ) -> ObservedBlockBundle | None:
        return self._bundles.get((session_id, block_index))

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
        self._note_identity(session_id=session_id, encoder_version=encoder_version)
        key = (session_id, block_index)
        existing = self._bundles.get(key)
        if existing is not None and existing.prepare is not None:
            self._record_global_failure(
                f"duplicate prepare observation for session={session_id} block={block_index}",
                session_id=session_id,
                encoder_version=encoder_version,
            )
            # Do not overwrite earlier valid prepare evidence.
            return
        try:
            _require_chunk_matches_block(chunk_id=chunk_id, block_index=block_index)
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
            prepare_store_version = int(snapshot.root.store_version)
            if prepare_store_version != block_index:
                raise ContractValidationError(
                    "prepare-time store version must equal block_index"
                )
            prepare = _PrepareObservation(
                session_id=session_id,
                encoder_version=encoder_version,
                block_index=block_index,
                chunk_id=chunk_id,
                prepare_store_version=prepare_store_version,
                shortlist_ids=tuple(shortlist_ids),
                prepare_snapshot_payload=freeze_jsonish(payload),
                prepare_snapshot_payload_sha256=digest,
                exact_record_content_hashes=hashes,
                prepare_chunk_ids=tuple(int(v) for v in payload["chunk_ids"]),
            )
            if existing is None:
                self._bundles[key] = ObservedBlockBundle(prepare=prepare)
            else:
                existing.prepare = prepare
        except _OBSERVE_ERRORS as error:
            self._record_global_failure(
                f"prepare observation failed session={session_id} block={block_index}: {error}",
                session_id=session_id,
                encoder_version=encoder_version,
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
        self._note_identity(session_id=session_id, encoder_version=encoder_version)
        key = (session_id, block_index)
        bundle = self._bundles.get(key)
        if bundle is None or bundle.prepare is None:
            self._record_global_failure(
                f"encode observed without prepare session={session_id} block={block_index}",
                session_id=session_id,
                encoder_version=encoder_version,
            )
            return
        if bundle.encode is not None:
            bundle.failure_reasons.append(
                f"duplicate encode observation for session={session_id} block={block_index}"
            )
            # Do not overwrite earlier encode evidence.
            return
        if bundle.publish is not None:
            bundle.failure_reasons.append(
                f"encode after publish for session={session_id} block={block_index}"
            )
            return
        try:
            _require_chunk_matches_block(chunk_id=chunk_id, block_index=block_index)
            assert_no_current_or_future_ids(
                selected_chunk_ids, block_index=block_index
            )
            if chunk_id != bundle.prepare.chunk_id:
                bundle.failure_reasons.append(
                    "encode chunk_id disagrees with prepare chunk_id"
                )
            if block_index != bundle.prepare.block_index:
                bundle.failure_reasons.append(
                    "encode block_index disagrees with prepare block_index"
                )
            if session_id != bundle.prepare.session_id:
                bundle.failure_reasons.append("encode session_id disagrees with prepare")
            if encoder_version != bundle.prepare.encoder_version:
                bundle.failure_reasons.append(
                    "encode encoder_version disagrees with prepare"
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
            # Only store encode observation when identity checks for prepare bind hold;
            # still record the observation object for auditability when source is unbound.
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
        self._note_identity(session_id=session_id, encoder_version=encoder_version)
        key = (session_id, block_index)
        bundle = self._bundles.get(key)
        if bundle is None or bundle.prepare is None:
            self._record_global_failure(
                f"publish observed without prepare session={session_id} block={block_index}",
                session_id=session_id,
                encoder_version=encoder_version,
            )
            return
        if bundle.encode is None:
            bundle.failure_reasons.append(
                f"publish observed without encode session={session_id} block={block_index}"
            )
            return
        if bundle.publish is not None:
            bundle.failure_reasons.append(
                f"duplicate publish observation for session={session_id} block={block_index}"
            )
            # Do not overwrite earlier publish evidence.
            return
        try:
            _require_chunk_matches_block(chunk_id=chunk_id, block_index=block_index)
            root = published.root
            if chunk_id != bundle.prepare.chunk_id:
                bundle.failure_reasons.append(
                    "publish chunk_id disagrees with prepare chunk_id"
                )
            if block_index != bundle.prepare.block_index:
                bundle.failure_reasons.append(
                    "publish block_index disagrees with prepare block_index"
                )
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
            if session_id != bundle.encode.session_id:
                bundle.failure_reasons.append(
                    "publish session_id disagrees with encode"
                )
            if encoder_version != bundle.encode.encoder_version:
                bundle.failure_reasons.append(
                    "publish encoder_version disagrees with encode"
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
        """Diagnostic runtime records. Tensor ids are process-local aids only."""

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

    def sealed_encode_observations(self) -> tuple[Card4EncodeObservation, ...]:
        """Digest-bound encode observations linked to prepare/publish seals.

        Durable proof excludes raw Python ``id()`` values. Observations are built
        only from observed encode/prepare/publish bundles.
        """

        sealed: list[Card4EncodeObservation] = []
        for key in sorted(self._bundles, key=lambda item: (item[0], item[1])):
            bundle = self._bundles[key]
            if (
                bundle.prepare is None
                or bundle.encode is None
                or bundle.publish is None
            ):
                continue
            if bundle.encode.encode_source != "pre_fusion":
                continue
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
            sealed.append(
                build_card4_encode_observation(
                    session_id=bundle.encode.session_id,
                    block_index=bundle.encode.block_index,
                    encoder_version=bundle.encode.encoder_version,
                    encode_input_digest=bundle.encode.encode_input_digest,
                    encode_input_is_pre_fusion=bundle.encode.encode_input_is_pre_fusion,
                    encode_input_is_not_fused=bundle.encode.encode_input_is_not_fused,
                    prepare_snapshot_payload_sha256=(
                        bundle.prepare.prepare_snapshot_payload_sha256
                    ),
                    published_store_version=bundle.publish.published_store_version,
                    model_state_sha256=self.model_state_sha256,
                    block_attestation_payload_sha256=sha256_hex(
                        canonical_json_bytes(attestation.primitive())
                    ),
                )
            )
        return seal_encode_observations(sealed)

    def _identity_for_materialize(self) -> tuple[str, str] | None:
        if len(self._session_ids) == 1 and len(self._encoder_versions) == 1:
            return next(iter(self._session_ids)), next(iter(self._encoder_versions))
        return None

    def _fail_evidence(
        self,
        *,
        session_id: str,
        encoder_version: str,
        failure_reasons: Sequence[str],
        blocks: Sequence[Card4BlockAttestation] = (),
    ) -> Card4ProvisionalEvidence:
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

    def materialize_provisional_evidence(
        self,
        *,
        expected_block_indices: Sequence[int],
    ) -> Card4ProvisionalEvidence:
        """Build Card 4 evidence from observed events plus an explicit block boundary.

        ``expected_block_indices`` must come from the actual diagnostic execution
        (for example the integrated session trace block indices). A nonempty
        observed-block list alone is never treated as complete-session proof.
        """

        try:
            expected = tuple(int(value) for value in expected_block_indices)
        except (TypeError, ValueError) as error:
            raise ContractValidationError(
                "expected_block_indices must be a sequence of integers"
            ) from error
        if any(isinstance(value, bool) for value in expected_block_indices):
            raise ContractValidationError(
                "expected_block_indices must not contain booleans"
            )
        if any(value < 0 for value in expected):
            raise ContractValidationError(
                "expected_block_indices must be nonnegative"
            )
        if len(set(expected)) != len(expected):
            raise ContractValidationError(
                "expected_block_indices must not contain duplicates"
            )

        failure_reasons = list(self._global_failures)
        identity = self._identity_for_materialize()

        # Protocol failures always beat MISSING, even with no prepare/session bundle.
        if failure_reasons and identity is None:
            session_id = (
                sorted(self._session_ids)[0] if self._session_ids else "unspecified"
            )
            encoder_version = (
                sorted(self._encoder_versions)[0]
                if self._encoder_versions
                else "unspecified"
            )
            return self._fail_evidence(
                session_id=session_id,
                encoder_version=encoder_version,
                failure_reasons=failure_reasons,
            )

        if identity is None:
            if failure_reasons:
                # Defensive: should be covered above, but never discard failures.
                return self._fail_evidence(
                    session_id="unspecified",
                    encoder_version="unspecified",
                    failure_reasons=failure_reasons,
                )
            if not self._bundles and not expected:
                return missing_card4_provisional_evidence(
                    synthetic_fixture=self.synthetic_fixture
                )
            if expected and not self._bundles:
                return self._fail_evidence(
                    session_id="unspecified",
                    encoder_version="unspecified",
                    failure_reasons=(
                        "expected_block_indices declared but no block observations were recorded",
                    ),
                )
            return self._fail_evidence(
                session_id="unspecified",
                encoder_version="unspecified",
                failure_reasons=(
                    "observer recorded multiple or missing session/encoder identities",
                    *failure_reasons,
                ),
            )

        session_id, encoder_version = identity
        if len(self._session_ids) != 1 or len(self._encoder_versions) != 1:
            return self._fail_evidence(
                session_id=session_id,
                encoder_version=encoder_version,
                failure_reasons=(
                    "observer recorded multiple session or encoder identities",
                    *failure_reasons,
                ),
            )

        blocks: list[Card4BlockAttestation] = []
        observed_indices: list[int] = []

        for key in sorted(self._bundles, key=lambda item: (item[0], item[1])):
            bundle_session, block_index = key
            bundle = self._bundles[key]
            failure_reasons.extend(bundle.failure_reasons)
            if bundle_session != session_id:
                failure_reasons.append(
                    f"bundle session {bundle_session} disagrees with envelope session"
                )
                continue
            if bundle.prepare is None:
                failure_reasons.append(
                    f"bundle for block {block_index} is missing prepare observation"
                )
                continue
            if bundle.encode is None or bundle.publish is None:
                failure_reasons.append(
                    f"incomplete PREPARE→ENCODE→PUBLISH chain for block {block_index}"
                )
                continue
            if bundle.encode.encode_source != "pre_fusion":
                failure_reasons.append(
                    f"block {block_index} encode source was not observed pre_fusion"
                )
                continue
            try:
                assert_no_current_or_future_ids(
                    bundle.encode.selected_chunk_ids,
                    block_index=bundle.prepare.block_index,
                )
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
                observed_indices.append(block_index)
            except _OBSERVE_ERRORS as error:
                failure_reasons.append(
                    f"attestation build failed for block {block_index}: {error}"
                )

        expected_set = set(expected)
        observed_set = set(observed_indices)
        if observed_set - expected_set:
            failure_reasons.append(
                "observed complete blocks are not a subset of expected_block_indices"
            )
        missing_expected = sorted(expected_set - observed_set)
        if missing_expected:
            failure_reasons.append(
                "expected_block_indices include blocks without a complete observed chain: "
                + ",".join(str(value) for value in missing_expected)
            )

        if failure_reasons:
            return self._fail_evidence(
                session_id=session_id,
                encoder_version=encoder_version,
                failure_reasons=failure_reasons,
                blocks=blocks,
            )

        if not expected:
            # Explicit empty boundary with no failures and no complete blocks.
            return missing_card4_provisional_evidence(
                session_id=session_id,
                encoder_version=encoder_version,
                synthetic_fixture=self.synthetic_fixture,
            )

        if not blocks:
            return missing_card4_provisional_evidence(
                session_id=session_id,
                encoder_version=encoder_version,
                synthetic_fixture=self.synthetic_fixture,
            )

        if not self.synthetic_fixture:
            return self._fail_evidence(
                session_id=session_id,
                encoder_version=encoder_version,
                failure_reasons=(
                    "production Card 4 PASS unavailable under observer-bound writer",
                ),
                blocks=blocks,
            )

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
        if bundle is None or bundle.prepare is None or bundle.publish is None:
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


def expected_block_indices_from_session_trace(block_count: int) -> tuple[int, ...]:
    """Derive the diagnostic expected-block boundary from an executed session."""

    if isinstance(block_count, bool) or not isinstance(block_count, int) or block_count < 0:
        raise ContractValidationError("block_count must be a nonnegative integer")
    return tuple(range(block_count))


def _protocol_check(observer: Card4IntegratedEvidenceObserver) -> BlockEvidenceObserver:
    return observer


__all__ = [
    "CARD4_GATE",
    "Card4EncodeObservation",
    "Card4IntegratedEvidenceObserver",
    "aggregate_card4_states",
    "assert_observer_matches_session_trace",
    "expected_block_indices_from_session_trace",
    "refuse_correctness_evidence_production_pass_injection",
    "reject_production_card4_pass",
]
