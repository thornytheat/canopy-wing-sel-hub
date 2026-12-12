"""Contracts for SQLite WAL dropzone safety rules, receipts, checkpoints, and rollback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Tuple


class OptimisticLockConflict(RuntimeError):
    """Raised when an update supplies a stale lock_version against persisted state."""


class UnknownRuleGenerationError(ValueError):
    """Raised when a caller refers to a safety rule generation absent from the ledger."""


@dataclass(frozen=True)
class SafetyRuleRow:
    """Persisted dropzone wind safety rule generation protected by optimistic lock."""

    rule_gen: str
    student_max_gust_kt: float
    licensed_max_gust_kt: float
    pro_swoop_max_gust_kt: float
    lock_version: int
    is_active: bool
    updated_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRow:
    """Persisted canopy ranker parameter checkpoint."""

    checkpoint_id: int
    rule_gen: str
    weights: Tuple[float, float, float, float]
    bias: float
    step_count: int
    lock_version: int
    source_tag: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class BatchReceiptRecord:
    """Idempotent commit receipt for a processed micro-batch request."""

    batch_id: str
    payload_digest: str
    rule_gen: str
    checkpoint_id: int
    response_json: str
    committed_at: int


@dataclass(frozen=True)
class ShardLedgerEntry:
    """Tracked airspace shard commit supporting late retraction and rollback."""

    shard_id: str
    batch_id: str
    status: str
    pre_checkpoint_id: int
    post_checkpoint_id: int
    retract_reason: str
    updated_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of retracting a late or faulty airspace shard."""

    shard_id: str
    already_retracted: bool
    retracted_entries: int
    restored_from_checkpoint_id: int | None
    new_checkpoint_version: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StoreOverview:
    """Summary of persisted rigging state for API diagnostics."""

    db_path: str
    journal_mode: str
    active_rule: SafetyRuleRow
    latest_checkpoint: CheckpointRow
    total_receipts: int
    active_shards: Tuple[str, ...]
    retracted_shards: Tuple[str, ...]
    open_batches: Tuple[str, ...] = ()
    settled_batches: Tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "journal_mode": self.journal_mode,
            "active_rule": self.active_rule.to_dict(),
            "latest_checkpoint": self.latest_checkpoint.to_dict(),
            "total_receipts": self.total_receipts,
            "active_shards": list(self.active_shards),
            "retracted_shards": list(self.retracted_shards),
            "open_batches": list(self.open_batches),
            "settled_batches": list(self.settled_batches),
        }


@dataclass(frozen=True)
class BatchAssemblyRow:
    """Persisted accumulation state for a batch whose shards have not all arrived yet."""

    batch_id: str
    window_start_sec: int
    window_end_sec: int
    window_unbounded: bool
    microbatch_size: int
    apply_training_step: bool
    requested_rule_gen: str | None
    shard_ids_json: str
    records_json: str
    pre_checkpoint_id: int
    status: str
    settled_checkpoint_id: int | None
    created_at: int
    updated_at: int

    def requested_shards(self) -> Tuple[str, ...]:
        return tuple(json.loads(self.shard_ids_json))

    def records(self) -> list[dict[str, Any]]:
        return [entry["record"] for entry in json.loads(self.records_json)]

    def record_keys(self) -> Tuple[Tuple[str, str, str, int], ...]:
        return tuple(tuple(entry["key"]) for entry in json.loads(self.records_json))

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "window_start_sec": self.window_start_sec,
            "window_end_sec": self.window_end_sec,
            "window_unbounded": self.window_unbounded,
            "microbatch_size": self.microbatch_size,
            "apply_training_step": self.apply_training_step,
            "requested_rule_gen": self.requested_rule_gen,
            "shard_ids": list(self.requested_shards()),
            "received_shard_ids": sorted({str(r.get("shard_id", "")) for r in self.records()}),
            "missing_shard_ids": list(self.missing_shards()),
            "pre_checkpoint_id": self.pre_checkpoint_id,
            "status": self.status,
            "settled_checkpoint_id": self.settled_checkpoint_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def missing_shards(self) -> Tuple[str, ...]:
        received = {str(r.get("shard_id", "")) for r in self.records()}
        return tuple(sorted(set(self.requested_shards()) - received))

