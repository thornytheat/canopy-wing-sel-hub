"""End-to-end dropzone canopy selection orchestration pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from canopy_wing_sel.chute_fold.service import fold_microbatch_sequence
from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import ingest_dropzone_batch, parse_sortie_record
from canopy_wing_sel.gust_fence.contracts import GustEnvelopePolicy
from canopy_wing_sel.gust_fence.service import evaluate_batch_fence, load_envelope_policy
from canopy_wing_sel.rigging_store.contracts import (
    BatchAssemblyRow, CheckpointRow, OptimisticLockConflict, UnknownRuleGenerationError,
)
from canopy_wing_sel.rigging_store.service import RiggingLedgerStore
from canopy_wing_sel.wind_rescale.service import fit_wind_profile, rescale_slot_batch
from canopy_wing_sel.wing_ranker.contracts import GradientAccumAudit
from canopy_wing_sel.wing_ranker.service import CanopyRankerEngine, load_canopy_catalog


def _compute_batch_digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _record_digest_entries(records: Sequence[CanopySortieRecord]) -> list[tuple[Any, ...]]:
    """Canonical per-record fingerprint independent of delivery order."""
    return [
        (r.sortie_id, r.dropzone_code, r.shard_id, r.slot_seq, r.timestamp_sec,
         r.canopy_sku, r.jumper_tier, r.jump_count, r.exit_weight_lb, r.canopy_area_sqft,
         r.aspect_ratio, r.surface_wind_kt, r.surface_gust_kt, r.aloft_shear_kt,
         r.is_padding, r.sensor_fault, r.target_preference)
        for r in records
    ]


class DropzoneSelectionPipeline:
    """Stateful dropzone canopy ranking pipeline backed by SQLite WAL rigging ledger."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._store = RiggingLedgerStore(db_path=db_path)
        self._base_policy = load_envelope_policy()
        self._catalog = load_canopy_catalog()
        self._mutex = threading.RLock()
        ckpt = self._store.get_latest_checkpoint()
        self._ranker = CanopyRankerEngine(rule_gen=ckpt.rule_gen, catalog=self._catalog)
        self._ranker.load_snapshot(ckpt.rule_gen, ckpt.weights, ckpt.bias, ckpt.step_count)

    @property
    def store(self) -> RiggingLedgerStore:
        return self._store

    @property
    def ranker(self) -> CanopyRankerEngine:
        return self._ranker

    def close(self) -> None:
        self._store.close()

    def _policy_for(self, rule_gen: str) -> GustEnvelopePolicy:
        rule = self._store.get_registered_rule(rule_gen)
        if rule is None:
            raise UnknownRuleGenerationError(
                f"Safety rule generation '{rule_gen}' is not registered in the rigging ledger"
            )
        return GustEnvelopePolicy(
            rule.rule_gen, rule.student_max_gust_kt, rule.licensed_max_gust_kt, rule.pro_swoop_max_gust_kt,
            self._base_policy.anemometer_spike_delta_kt, self._base_policy.severe_shear_kt_per_kft,
            self._base_policy.pro_swoop_min_jumps, self._base_policy.pro_swoop_min_wl_psf,
            self._base_policy.pro_swoop_max_wl_psf, self._base_policy.pro_swoop_min_area_sqft,
        )

    def _reload_ranker_from_ledger(self) -> CheckpointRow:
        """Reset in-memory ranker to the last successfully committed snapshot."""
        latest = self._store.get_latest_checkpoint()
        self._ranker.load_snapshot(latest.rule_gen, latest.weights, latest.bias, latest.step_count)
        return latest

    def health_payload(self) -> dict[str, Any]:
        rule, ckpt = self._store.get_active_rule(), self._store.get_latest_checkpoint()
        return {
            "status": "ok", "service": "canopy_wing_sel", "active_rule_gen": rule.rule_gen,
            "rule_lock_version": rule.lock_version, "checkpoint_version": ckpt.lock_version,
        }

    def get_rigging_status(self) -> dict[str, Any]:
        return {
            "overview": self._store.get_overview().to_dict(),
            "safety_rules": [r.to_dict() for r in self._store.list_safety_rules()],
            "ranker_snapshot": self._ranker.snapshot().to_dict(),
            "open_batches": [b.to_dict() for b in self._store.list_open_batch_assemblies()],
        }

    def upgrade_safety_rule(
        self, rule_gen: str, student_max_gust_kt: float, licensed_max_gust_kt: float,
        pro_swoop_max_gust_kt: float, expected_version: int,
    ) -> dict[str, Any]:
        with self._mutex:
            updated = self._store.register_or_upgrade_rule(
                rule_gen, student_max_gust_kt, licensed_max_gust_kt, pro_swoop_max_gust_kt, expected_version,
            )
            audit = self._ranker.switch_rule_generation(updated.rule_gen)
            ckpt, snap = self._store.get_latest_checkpoint(), self._ranker.snapshot()
            saved = self._store.save_checkpoint(
                snap.rule_gen, snap.weights, snap.bias, snap.step_count, ckpt.lock_version,
                f"rule_upgrade:{updated.rule_gen}",
            )
            return {
                "active_rule": updated.to_dict(), "gradient_reset_audit": audit.to_dict(),
                "checkpoint": saved.to_dict(),
            }

    def retract_shard(self, shard_id: str, reason: str = "late_retraction") -> dict[str, Any]:
        with self._mutex:
            result = self._store.retract_airspace_shard(shard_id, reason=reason)
            latest = self._reload_ranker_from_ledger()
            return {"retraction": result.to_dict(), "active_checkpoint": latest.to_dict()}

    # ------------------------------------------------------------------ #
    # Batch lifecycle: staged deliveries -> adjudicated atomic settlement
    # ------------------------------------------------------------------ #

    def _whole_batch_digest(
        self, assembly: BatchAssemblyRow, rule_gen: str, apply_training_step: bool,
    ) -> str:
        records = assembly.records()
        parsed = [parse_sortie_record(item) for item in records]
        ordered = sorted(parsed, key=lambda r: (r.dropzone_code, r.canopy_sku, r.sortie_id, r.slot_seq))
        return _compute_batch_digest({
            "batch_id": assembly.batch_id, "rule_gen": rule_gen,
            "ws": assembly.window_start_sec, "we": assembly.window_end_sec,
            "unbounded": assembly.window_unbounded,
            "mb": assembly.microbatch_size, "train": apply_training_step,
            "rows": _record_digest_entries(ordered),
        })

    def _delivery_digest(
        self, batch_id: str, parsed: Sequence[CanopySortieRecord], rule_gen: str | None,
        window_start_sec: int | None, window_end_sec: int | None,
        microbatch_size: int, apply_training_step: bool,
    ) -> str:
        return _compute_batch_digest({
            "batch_id": batch_id, "rule_gen": rule_gen, "ws": window_start_sec, "we": window_end_sec,
            "mb": microbatch_size, "train": apply_training_step,
            "rows": _record_digest_entries(parsed),
        })

    def _decide_settlement_rule(self, requested_rule_gen: str | None) -> str:
        """Adjudicate which registered rule generation settles the batch.

        A caller-requested generation must already be registered. When a concurrent upgrade
        has superseded it, the ledger's active generation wins so that release verdict, safety
        policy and training snapshot all share one registered generation.
        """
        active = self._store.get_active_rule()
        if requested_rule_gen is None:
            return active.rule_gen
        registered = self._store.get_registered_rule(requested_rule_gen)
        if registered is None:
            raise UnknownRuleGenerationError(
                f"Safety rule generation '{requested_rule_gen}' is not registered in the rigging ledger"
            )
        return active.rule_gen

    def _evaluate_assembly(
        self, assembly: BatchAssemblyRow, rule_gen: str, apply_training_step: bool,
    ) -> tuple[dict[str, Any], tuple[Sequence[float], float, int, str] | None, CheckpointRow]:
        """Recompute the whole assembled batch under one rule generation, from the last snapshot.

        Returns the response payload, an optional new snapshot, and the checkpoint the evaluation
        was based on. That base is the optimistic-lock precondition for settlement, so any
        concurrent writer landing during evaluation turns into a write conflict instead of
        silently overwriting the concurrent snapshot with stale-base weights.
        """
        parsed = [parse_sortie_record(item) for item in assembly.records()]
        policy = self._policy_for(rule_gen)
        window = (
            DropzoneWindowSpec(assembly.window_start_sec, assembly.window_end_sec, allow_unbounded=True)
            if assembly.window_unbounded
            else DropzoneWindowSpec(assembly.window_start_sec, assembly.window_end_sec)
        )
        plan = ingest_dropzone_batch(parsed, window=window, microbatch_size=assembly.microbatch_size)
        prof_rev = f"profile-{rule_gen}"
        profile = fit_wind_profile(plan.slots, profile_rev=prof_rev)
        vectors = rescale_slot_batch(plan.slots, profile, expected_rev=prof_rev)
        decisions, f_weights, f_summary = evaluate_batch_fence(vectors, policy)

        vec_by_key = {vec.canonical_key: vec for vec in vectors}
        mb_vecs = [[vec_by_key[s.canonical_key] for s in mb.slots] for mb in plan.microbatches]
        aggregate = fold_microbatch_sequence(mb_vecs, sample_weights=f_weights)

        # Rebuild ranker state from the last successfully committed snapshot so a restarted
        # process or a retried batch reproduces exactly the whole-batch result.
        base = self._reload_ranker_from_ledger()
        rule_bind = self._ranker.active_rule_gen != rule_gen
        if rule_bind:
            self._ranker.switch_rule_generation(rule_gen)

        step_audit: GradientAccumAudit | None = None
        snapshot_payload: tuple[Sequence[float], float, int, str] | None = None
        if apply_training_step:
            for chunk in mb_vecs:
                self._ranker.accumulate_microbatch(chunk, fence_weights=f_weights, rule_gen=rule_gen)
            step_audit = self._ranker.commit_accumulated_step()
            snap = self._ranker.snapshot()
            snapshot_payload = (snap.weights, snap.bias, snap.step_count, f"batch:{assembly.batch_id}")
        elif rule_bind:
            snap = self._ranker.snapshot()
            snapshot_payload = (snap.weights, snap.bias, snap.step_count, f"rule_bind:{rule_gen}")

        ranked = self._ranker.rank_candidates(vectors, decisions, aggregate=aggregate)
        payload: dict[str, Any] = {
            "batch_id": assembly.batch_id, "rule_gen": rule_gen,
            "intake": plan.to_summary_dict(), "profile_rev": profile.profile_rev,
            "aggregate": aggregate.to_dict(), "fence_summary": f_summary.to_dict(),
            "ranked_candidates": [c.to_dict() for c in ranked],
            "training_step_audit": (step_audit.to_dict() if step_audit is not None else None),
            "source_shards": list(aggregate.source_shards),
        }
        return payload, snapshot_payload, base

    def rank_batch(
        self, records: Sequence[Mapping[str, Any] | CanopySortieRecord], batch_id: str,
        window_start_sec: int | None = None, window_end_sec: int | None = None,
        rule_gen: str | None = None, microbatch_size: int = 8, apply_training_step: bool = False,
        expected_shard_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Stage one delivery, and settle atomically once every expected shard has arrived."""
        with self._mutex:
            parsed = [parse_sortie_record(item) for item in records]
            delivery_digest = self._delivery_digest(
                batch_id, parsed, rule_gen, window_start_sec, window_end_sec, microbatch_size, apply_training_step,
            )

            settled = self._store.lookup_receipt(batch_id)
            if settled is not None:
                assembly = self._store.get_batch_assembly(batch_id)
                if assembly is not None and self._delivery_matches_settled(
                    assembly, parsed, rule_gen, window_start_sec, window_end_sec,
                    microbatch_size, apply_training_step,
                ):
                    cached = json.loads(settled.response_json)
                    cached["idempotent_replay"] = True
                    return cached
                raise OptimisticLockConflict(
                    f"Idempotency key '{batch_id}' reused with content differing from the settled batch"
                )

            if rule_gen is not None and not self._store.is_rule_registered(rule_gen):
                raise UnknownRuleGenerationError(
                    f"Safety rule generation '{rule_gen}' is not registered in the rigging ledger"
                )

            if window_start_sec is not None and window_end_sec is not None:
                window = DropzoneWindowSpec(window_start_sec, window_end_sec)
                unbounded = False
            else:
                window = DropzoneWindowSpec(0, 1, allow_unbounded=True)
                unbounded = True

            record_payloads = [self._record_payload(r) for r in parsed]
            record_keys = [
                (r.dropzone_code, r.canopy_sku, r.sortie_id, int(r.slot_seq)) for r in parsed
            ]
            expected = tuple(sorted({str(s) for s in (expected_shard_ids or ())}))
            if not expected:
                expected = tuple(sorted({r.shard_id for r in parsed}))

            assembly, response, replayed = self._store.stage_batch_delivery(
                batch_id=batch_id,
                window_start_sec=window.window_start_sec,
                window_end_sec=window.window_end_sec,
                window_unbounded=unbounded,
                microbatch_size=microbatch_size,
                apply_training_step=apply_training_step,
                requested_rule_gen=rule_gen,
                expected_shard_ids=expected,
                records=record_payloads,
                record_keys=record_keys,
                delivery_digest=delivery_digest,
                response_payload={"batch_id": batch_id, "rule_gen": rule_gen, "microbatch_size": microbatch_size},
            )
            if replayed:
                return response

            missing = assembly.missing_shards()
            if missing:
                response["missing_shard_ids"] = list(missing)
                response["received_shard_ids"] = sorted({str(r.get("shard_id", "")) for r in assembly.records()})
                response["checkpoint_version"] = self._store.get_latest_checkpoint().lock_version
                return response

            # Completion — prompt settlement under one system-adjudicated registered rule.
            target_gen = self._decide_settlement_rule(assembly.requested_rule_gen)
            payload, snapshot_payload, base = self._evaluate_assembly(
                assembly, target_gen, assembly.apply_training_step,
            )
            whole_digest = self._whole_batch_digest(assembly, target_gen, bool(assembly.apply_training_step))
            try:
                committed, _, post = self._store.settle_batch(
                    batch_id=batch_id,
                    payload_digest=whole_digest,
                    rule_gen=target_gen,
                    response_payload=payload,
                    shard_ids=assembly.requested_shards(),
                    expected_checkpoint_id=base.checkpoint_id,
                    checkpoint=snapshot_payload,
                )
            except OptimisticLockConflict:
                # A concurrent writer won the ledger; discard the uncommitted in-memory step so
                # the next batch starts from the last successfully committed snapshot.
                self._reload_ranker_from_ledger()
                raise
            self._ranker.load_snapshot(post.rule_gen, post.weights, post.bias, post.step_count)
            return committed

    @staticmethod
    def _delivery_matches_settled(
        assembly: BatchAssemblyRow,
        parsed: Sequence[CanopySortieRecord],
        rule_gen: str | None,
        window_start_sec: int | None,
        window_end_sec: int | None,
        microbatch_size: int,
        apply_training_step: bool,
    ) -> bool:
        """A settled batch may only be replayed by a delivery of records and options it already has."""
        if bool(apply_training_step) != bool(assembly.apply_training_step):
            return False
        if int(microbatch_size) != int(assembly.microbatch_size):
            return False
        if rule_gen is not None and assembly.requested_rule_gen is not None and rule_gen != assembly.requested_rule_gen:
            return False
        if window_start_sec is not None and window_end_sec is not None:
            if assembly.window_unbounded:
                return False
            if (int(window_start_sec), int(window_end_sec)) != (
                assembly.window_start_sec, assembly.window_end_sec,
            ):
                return False
        stored = {
            (entry["record"]["dropzone_code"], entry["record"]["canopy_sku"],
             entry["record"]["sortie_id"], int(entry["record"]["slot_seq"])): entry["record"]
            for entry in json.loads(assembly.records_json)
        }
        if not parsed:
            return False
        for record in parsed:
            key = (record.dropzone_code, record.canopy_sku, record.sortie_id, int(record.slot_seq))
            if stored.get(key) != DropzoneSelectionPipeline._record_payload(record):
                return False
        return True

    @staticmethod
    def _record_payload(record: CanopySortieRecord) -> dict[str, Any]:
        return {
            "sortie_id": record.sortie_id, "dropzone_code": record.dropzone_code,
            "shard_id": record.shard_id, "slot_seq": record.slot_seq,
            "timestamp_sec": record.timestamp_sec, "canopy_sku": record.canopy_sku,
            "jumper_tier": record.jumper_tier, "jump_count": record.jump_count,
            "exit_weight_lb": record.exit_weight_lb, "canopy_area_sqft": record.canopy_area_sqft,
            "aspect_ratio": record.aspect_ratio, "surface_wind_kt": record.surface_wind_kt,
            "surface_gust_kt": record.surface_gust_kt, "aloft_shear_kt": record.aloft_shear_kt,
            "is_padding": record.is_padding, "sensor_fault": record.sensor_fault,
            "target_preference": record.target_preference,
        }
