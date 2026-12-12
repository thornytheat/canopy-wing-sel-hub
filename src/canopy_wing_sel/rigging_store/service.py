"""SQLite WAL rigging ledger with idempotency, optimistic locks, and shard rollback."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping, Sequence, Tuple

from canopy_wing_sel.gust_fence.contracts import GustEnvelopePolicy
from canopy_wing_sel.wing_ranker.contracts import RankerHyperParams

from .contracts import (
    BatchAssemblyRow, BatchReceiptRecord, CheckpointRow, OptimisticLockConflict,
    RetractionResult, SafetyRuleRow, StoreOverview,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS safety_rules ("
    "rule_gen TEXT PRIMARY KEY, student_max_gust_kt REAL NOT NULL, "
    "licensed_max_gust_kt REAL NOT NULL, pro_swoop_max_gust_kt REAL NOT NULL, "
    "lock_version INTEGER NOT NULL, is_active INTEGER NOT NULL, updated_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS ranker_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_gen TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, "
    "lock_version INTEGER NOT NULL UNIQUE, source_tag TEXT NOT NULL, created_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_receipts ("
    "batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, rule_gen TEXT NOT NULL, "
    "checkpoint_id INTEGER NOT NULL, response_json TEXT NOT NULL, committed_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shard_ledger ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, "
    "status TEXT NOT NULL, pre_checkpoint_id INTEGER NOT NULL, post_checkpoint_id INTEGER NOT NULL, "
    "retract_reason TEXT NOT NULL DEFAULT '', updated_at INTEGER NOT NULL, UNIQUE(shard_id, batch_id));"
    "CREATE TABLE IF NOT EXISTS batch_assemblies ("
    "batch_id TEXT PRIMARY KEY, window_start_sec INTEGER NOT NULL, window_end_sec INTEGER NOT NULL, "
    "window_unbounded INTEGER NOT NULL DEFAULT 0, microbatch_size INTEGER NOT NULL, "
    "apply_training_step INTEGER NOT NULL, requested_rule_gen TEXT, shard_ids_json TEXT NOT NULL, "
    "records_json TEXT NOT NULL, pre_checkpoint_id INTEGER NOT NULL, status TEXT NOT NULL, "
    "settled_checkpoint_id INTEGER, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_deliveries ("
    "batch_id TEXT NOT NULL, delivery_digest TEXT NOT NULL, response_json TEXT NOT NULL, "
    "created_at INTEGER NOT NULL, PRIMARY KEY (batch_id, delivery_digest));"
)

BATCH_STATUS_PENDING = "PENDING"
BATCH_STATUS_SETTLED = "SETTLED"


class RiggingLedgerStore:
    """Thread-safe SQLite WAL store for dropzone safety rules, checkpoints, and receipts."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._configure_pragmas()
        self._init_schema_and_seed()

    def _configure_pragmas(self) -> str:
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        cur.execute("PRAGMA busy_timeout = 5000")
        if self._db_path != ":memory:":
            mode = cur.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            cur.execute("PRAGMA synchronous = NORMAL")
            return str(mode).lower()
        return str(cur.execute("PRAGMA journal_mode").fetchone()[0]).lower()

    def _begin_immediate(self) -> None:
        """Take the write lock before any read-modify-write so cross-process writers serialize."""
        if self._conn.in_transaction:
            return
        self._conn.execute("BEGIN IMMEDIATE")

    @contextlib.contextmanager
    def _write_txn(self):
        """Serialized read-modify-write transaction: acquire the writer lock first, commit or roll back."""
        with self._lock:
            self._begin_immediate()
            try:
                yield self._conn
            except BaseException:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def _init_schema_and_seed(self) -> None:
        now, policy, defaults = int(time.time()), GustEnvelopePolicy(), RankerHyperParams()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA_SQL)
            if self._conn.execute("SELECT COUNT(*) FROM safety_rules").fetchone()[0] == 0:
                self._conn.execute(
                    "INSERT INTO safety_rules VALUES (?, ?, ?, ?, 1, 1, ?)",
                    (policy.rule_gen, policy.student_max_gust_kt, policy.licensed_max_gust_kt, policy.pro_swoop_max_gust_kt, now),
                )
            if self._conn.execute("SELECT COUNT(*) FROM ranker_checkpoints").fetchone()[0] == 0:
                self._conn.execute(
                    "INSERT INTO ranker_checkpoints (rule_gen, weights_json, bias, step_count, lock_version, source_tag, created_at) "
                    "VALUES (?, ?, ?, 0, 1, 'bootstrap', ?)",
                    (policy.rule_gen, json.dumps(list(defaults.default_weights)), defaults.default_bias, now),
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_active_rule(self) -> SafetyRuleRow:
        with self._lock:
            row = self._conn.execute("SELECT * FROM safety_rules WHERE is_active = 1 ORDER BY lock_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No active safety rule found in rigging ledger")
            return self._row_to_rule(row)

    def get_registered_rule(self, rule_gen: str) -> SafetyRuleRow | None:
        """Return a registered safety rule generation regardless of active status."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM safety_rules WHERE rule_gen = ?", (rule_gen,)).fetchone()
            return self._row_to_rule(row) if row is not None else None

    def is_rule_registered(self, rule_gen: str) -> bool:
        return self.get_registered_rule(rule_gen) is not None

    def list_safety_rules(self) -> Tuple[SafetyRuleRow, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM safety_rules ORDER BY lock_version ASC, rule_gen ASC").fetchall()
            return tuple(self._row_to_rule(r) for r in rows)

    def register_or_upgrade_rule(
        self, rule_gen: str, student_max_gust_kt: float, licensed_max_gust_kt: float,
        pro_swoop_max_gust_kt: float, expected_version: int,
    ) -> SafetyRuleRow:
        """Promote a safety rule generation guarded by optimistic lock_version check."""
        now = int(time.time())
        with self._write_txn():
            active = self.get_active_rule()
            if active.lock_version != expected_version:
                raise OptimisticLockConflict(f"Safety rule lock conflict: expected {expected_version}, current {active.lock_version}")
            next_ver = active.lock_version + 1
            cur = self._conn.execute(
                "UPDATE safety_rules SET is_active = 0 WHERE rule_gen = ? AND lock_version = ?",
                (active.rule_gen, expected_version),
            )
            if cur.rowcount != 1:
                raise OptimisticLockConflict(f"Concurrent rule modification detected for version {expected_version}")
            exists = self._conn.execute("SELECT 1 FROM safety_rules WHERE rule_gen = ?", (rule_gen,)).fetchone()
            if exists is not None:
                self._conn.execute(
                    "UPDATE safety_rules SET student_max_gust_kt=?, licensed_max_gust_kt=?, pro_swoop_max_gust_kt=?, "
                    "lock_version=?, is_active=1, updated_at=? WHERE rule_gen=?",
                    (float(student_max_gust_kt), float(licensed_max_gust_kt), float(pro_swoop_max_gust_kt), next_ver, now, rule_gen),
                )
            else:
                self._conn.execute(
                    "INSERT INTO safety_rules VALUES (?, ?, ?, ?, ?, 1, ?)",
                    (rule_gen, float(student_max_gust_kt), float(licensed_max_gust_kt), float(pro_swoop_max_gust_kt), next_ver, now),
                )
            return self.get_active_rule()

    def get_latest_checkpoint(self) -> CheckpointRow:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ranker_checkpoints ORDER BY lock_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No checkpoint found in rigging ledger")
            return self._row_to_checkpoint(row)

    def get_checkpoint_by_id(self, checkpoint_id: int) -> CheckpointRow | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ranker_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def save_checkpoint(
        self, rule_gen: str, weights: Sequence[float], bias: float,
        step_count: int, expected_version: int, source_tag: str = "step",
    ) -> CheckpointRow:
        """Persist a new ranker checkpoint enforcing optimistic lock_version check."""
        now = int(time.time())
        with self._write_txn():
            latest = self.get_latest_checkpoint()
            if latest.lock_version != expected_version:
                raise OptimisticLockConflict(f"Checkpoint lock conflict: expected {expected_version}, current {latest.lock_version}")
            next_ver = latest.lock_version + 1
            try:
                cur = self._conn.execute(
                    "INSERT INTO ranker_checkpoints (rule_gen, weights_json, bias, step_count, lock_version, source_tag, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (rule_gen, json.dumps([float(w) for w in weights]), float(bias), int(step_count), next_ver, source_tag, now),
                )
            except sqlite3.IntegrityError as exc:
                raise OptimisticLockConflict(f"Checkpoint version {next_ver} written concurrently") from exc
            row = self._conn.execute("SELECT * FROM ranker_checkpoints WHERE checkpoint_id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_checkpoint(row)

    def lookup_receipt(self, batch_id: str) -> BatchReceiptRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            return BatchReceiptRecord(
                str(row["batch_id"]), str(row["payload_digest"]), str(row["rule_gen"]),
                int(row["checkpoint_id"]), str(row["response_json"]), int(row["committed_at"]),
            )

    def commit_batch_receipt(
        self, batch_id: str, payload_digest: str, rule_gen: str, response_payload: Mapping[str, Any],
        shard_ids: Sequence[str], pre_checkpoint_id: int, post_checkpoint_id: int,
    ) -> Tuple[dict[str, Any], bool]:
        """Atomically store idempotent batch receipt and shard ledger rows."""
        now = int(time.time())
        with self._write_txn():
            existing = self.lookup_receipt(batch_id)
            if existing is not None:
                if existing.payload_digest != payload_digest:
                    raise OptimisticLockConflict(f"Idempotency key '{batch_id}' reused with mismatched digest")
                cached = json.loads(existing.response_json)
                cached["idempotent_replay"] = True
                return cached, True
            serialized = json.dumps(response_payload, ensure_ascii=False, sort_keys=True)
            self._conn.execute(
                "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, ?, ?)",
                (batch_id, payload_digest, rule_gen, post_checkpoint_id, serialized, now),
            )
            for shard_id in sorted(set(shard_ids)):
                self._conn.execute(
                    "INSERT OR IGNORE INTO shard_ledger (shard_id, batch_id, status, pre_checkpoint_id, post_checkpoint_id, retract_reason, updated_at) "
                    "VALUES (?, ?, 'ACTIVE', ?, ?, '', ?)",
                    (shard_id, batch_id, pre_checkpoint_id, post_checkpoint_id, now),
                )
            fresh = dict(response_payload)
            fresh["idempotent_replay"] = False
            return fresh, False

    def retract_airspace_shard(self, shard_id: str, reason: str = "late_retraction") -> RetractionResult:
        """Retract a late/anomalous airspace shard and restore pre-shard checkpoint snapshot."""
        now = int(time.time())
        with self._write_txn():
            active_rows = self._conn.execute(
                "SELECT * FROM shard_ledger WHERE shard_id = ? AND status = 'ACTIVE' ORDER BY id ASC", (shard_id,)
            ).fetchall()
            latest = self.get_latest_checkpoint()
            if not active_rows:
                prior = self._conn.execute(
                    "SELECT COUNT(*) FROM shard_ledger WHERE shard_id = ? AND status = 'RETRACTED'", (shard_id,)
                ).fetchone()[0]
                return RetractionResult(shard_id, prior > 0, 0, None, latest.lock_version, reason)

            target_id = int(active_rows[0]["pre_checkpoint_id"])
            self._conn.execute(
                "UPDATE shard_ledger SET status='RETRACTED', retract_reason=?, updated_at=? WHERE shard_id=? AND status='ACTIVE'",
                (reason, now, shard_id),
            )
            target_ckpt = self.get_checkpoint_by_id(target_id)
            if target_ckpt is None:
                return RetractionResult(shard_id, False, len(active_rows), None, latest.lock_version, reason)
            restored = self.save_checkpoint(
                target_ckpt.rule_gen, target_ckpt.weights, target_ckpt.bias,
                target_ckpt.step_count, latest.lock_version, f"rollback:{shard_id}",
            )
            return RetractionResult(shard_id, False, len(active_rows), target_ckpt.checkpoint_id, restored.lock_version, reason)

    def get_overview(self) -> StoreOverview:
        with self._lock:
            receipts_cnt = int(self._conn.execute("SELECT COUNT(*) FROM batch_receipts").fetchone()[0])
            active = tuple(str(r["shard_id"]) for r in self._conn.execute(
                "SELECT DISTINCT shard_id FROM shard_ledger WHERE status='ACTIVE' ORDER BY shard_id ASC"
            ).fetchall())
            retracted = tuple(str(r["shard_id"]) for r in self._conn.execute(
                "SELECT DISTINCT shard_id FROM shard_ledger WHERE status='RETRACTED' ORDER BY shard_id ASC"
            ).fetchall())
            open_batches = tuple(str(r["batch_id"]) for r in self._conn.execute(
                "SELECT batch_id FROM batch_assemblies WHERE status=? ORDER BY created_at ASC, batch_id ASC",
                (BATCH_STATUS_PENDING,),
            ).fetchall())
            settled_batches = tuple(str(r["batch_id"]) for r in self._conn.execute(
                "SELECT batch_id FROM batch_assemblies WHERE status=? ORDER BY created_at ASC, batch_id ASC",
                (BATCH_STATUS_SETTLED,),
            ).fetchall())
            return StoreOverview(
                self._db_path, self._journal_mode, self.get_active_rule(),
                self.get_latest_checkpoint(), receipts_cnt, active, retracted,
                open_batches, settled_batches,
            )

    # ------------------------------------------------------------------ #
    # Multi-delivery batch assembly and prompt settlement
    # ------------------------------------------------------------------ #

    def get_batch_assembly(self, batch_id: str) -> BatchAssemblyRow | None:
        """Return persisted assembly state for a batch that may arrive in parts."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_assemblies WHERE batch_id = ?", (batch_id,)).fetchone()
            return self._row_to_assembly(row) if row is not None else None

    def list_open_batch_assemblies(self) -> Tuple[BatchAssemblyRow, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM batch_assemblies WHERE status=? ORDER BY created_at ASC, batch_id ASC",
                (BATCH_STATUS_PENDING,),
            ).fetchall()
            return tuple(self._row_to_assembly(r) for r in rows)

    def lookup_delivery(self, batch_id: str, delivery_digest: str) -> str | None:
        """Return cached response JSON for one already-seen delivery payload."""
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM batch_deliveries WHERE batch_id = ? AND delivery_digest = ?",
                (batch_id, delivery_digest),
            ).fetchone()
            return str(row["response_json"]) if row is not None else None

    def stage_batch_delivery(
        self,
        batch_id: str,
        window_start_sec: int,
        window_end_sec: int,
        window_unbounded: bool,
        microbatch_size: int,
        apply_training_step: bool,
        requested_rule_gen: str | None,
        expected_shard_ids: Sequence[str],
        records: Sequence[Mapping[str, Any]],
        record_keys: Sequence[Sequence[Any]],
        delivery_digest: str,
        response_payload: Mapping[str, Any],
    ) -> tuple[BatchAssemblyRow, dict[str, Any], bool]:
        """Atomically merge one delivery into its batch assembly (per-shard replace semantics).

        Returns the persisted assembly, the response to emit, and whether the delivery is a replay.
        """
        now = int(time.time())
        with self._write_txn():
            existing = self.get_batch_assembly(batch_id)
            if existing is not None and existing.status == BATCH_STATUS_SETTLED:
                # Another process settled this batch while our delivery was in flight; never
                # regress a settled assembly back to PENDING, just hand back the receipt.
                receipt = self.lookup_receipt(batch_id)
                if receipt is not None:
                    replay = json.loads(receipt.response_json)
                    replay["idempotent_replay"] = True
                    return existing, replay, True
                raise OptimisticLockConflict(f"Batch '{batch_id}' was settled concurrently")
            cached = self.lookup_delivery(batch_id, delivery_digest)
            if cached is not None:
                replay = json.loads(cached)
                replay["idempotent_replay"] = True
                complete_pending = (
                    existing is not None
                    and existing.status == BATCH_STATUS_PENDING
                    and not existing.missing_shards()
                )
                if not complete_pending:
                    # Genuine replay: either still short of shards, or already settled.
                    return self._require_assembly(batch_id), replay, True
                # Previously staged but never settled (e.g. a lost settlement race): fall
                # through so the caller can retry settlement with the same delivery payload.

            entries: dict[tuple[str, str, str, int], dict[str, Any]] = {}
            if existing is not None:
                for entry in json.loads(existing.records_json):
                    key = entry["key"]
                    entries[(str(key[0]), str(key[1]), str(key[2]), int(key[3]))] = entry
                expected = set(existing.requested_shards())
            else:
                expected = set()
            expected |= {str(s) for s in expected_shard_ids}

            for key, record in zip(record_keys, records):
                canonical = (str(key[0]), str(key[1]), str(key[2]), int(key[3]))
                entries[canonical] = {
                    "key": [canonical[0], canonical[1], canonical[2], canonical[3]],
                    "record": dict(record),
                }

            ordered = [entries[key] for key in sorted(entries)]
            shard_ids = sorted(expected)
            if existing is None:
                pre_ckpt_id = self.get_latest_checkpoint().checkpoint_id
                self._conn.execute(
                    "INSERT INTO batch_assemblies (batch_id, window_start_sec, window_end_sec, window_unbounded, "
                    "microbatch_size, apply_training_step, requested_rule_gen, shard_ids_json, records_json, "
                    "pre_checkpoint_id, status, settled_checkpoint_id, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                    (
                        batch_id, int(window_start_sec), int(window_end_sec), int(bool(window_unbounded)),
                        int(microbatch_size), int(bool(apply_training_step)), requested_rule_gen,
                        json.dumps(shard_ids), json.dumps(ordered), int(pre_ckpt_id),
                        BATCH_STATUS_PENDING, now, now,
                    ),
                )
            else:
                # The first delivery defines the release window and training flags of the batch.
                merged_rule_gen = requested_rule_gen if requested_rule_gen is not None else existing.requested_rule_gen
                self._conn.execute(
                    "UPDATE batch_assemblies SET requested_rule_gen=?, shard_ids_json=?, records_json=?, "
                    "status=?, updated_at=? WHERE batch_id=?",
                    (
                        merged_rule_gen, json.dumps(shard_ids), json.dumps(ordered),
                        BATCH_STATUS_PENDING, now, batch_id,
                    ),
                )

            payload = dict(response_payload)
            payload.setdefault("batch_id", batch_id)
            payload["status"] = BATCH_STATUS_PENDING
            payload["settled"] = False
            serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            self._conn.execute(
                "INSERT OR REPLACE INTO batch_deliveries VALUES (?, ?, ?, ?)",
                (batch_id, delivery_digest, serialized, now),
            )
            assembly = self._require_assembly(batch_id)
            payload["missing_shard_ids"] = list(assembly.missing_shards())
            payload["received_shard_ids"] = sorted({str(r.get("shard_id", "")) for r in assembly.records()})
            return assembly, payload, False

    def discard_batch_assembly(self, batch_id: str) -> None:
        """Drop an unsettled assembly, e.g. when the caller abandons a partial round."""
        with self._write_txn():
            self._conn.execute(
                "DELETE FROM batch_assemblies WHERE batch_id = ? AND status = ?",
                (batch_id, BATCH_STATUS_PENDING),
            )

    def settle_batch(
        self,
        batch_id: str,
        payload_digest: str,
        rule_gen: str,
        response_payload: Mapping[str, Any],
        shard_ids: Sequence[str],
        expected_checkpoint_id: int,
        checkpoint: tuple[Sequence[float], float, int, str] | None,
    ) -> tuple[dict[str, Any], bool, CheckpointRow]:
        """Atomically settle a fully received batch under one registered rule generation.

        The release verdict, training snapshot, idempotent receipt and shard ledger rows are
        written in a single transaction. A stale ``expected_checkpoint_id`` aborts the whole
        transaction with :class:`OptimisticLockConflict` leaving no partial state behind.
        """
        now = int(time.time())
        with self._write_txn():
            existing = self.lookup_receipt(batch_id)
            if existing is not None:
                if existing.payload_digest != payload_digest:
                    raise OptimisticLockConflict(f"Idempotency key '{batch_id}' reused with mismatched digest")
                cached = json.loads(existing.response_json)
                cached["idempotent_replay"] = True
                return cached, True, self.get_latest_checkpoint()
            registered = self.get_registered_rule(rule_gen)
            if registered is None:
                raise ValueError(f"Safety rule generation '{rule_gen}' is not registered in the rigging ledger")
            latest = self.get_latest_checkpoint()
            if latest.checkpoint_id != int(expected_checkpoint_id):
                raise OptimisticLockConflict(
                    f"Batch settlement conflict: base checkpoint {expected_checkpoint_id} is stale, "
                    f"latest {latest.checkpoint_id}"
                )

            if checkpoint is not None:
                weights, bias, step_count, source_tag = checkpoint
                next_ver = latest.lock_version + 1
                try:
                    cur = self._conn.execute(
                        "INSERT INTO ranker_checkpoints (rule_gen, weights_json, bias, step_count, lock_version, "
                        "source_tag, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            rule_gen, json.dumps([float(w) for w in weights]), float(bias),
                            int(step_count), next_ver, source_tag, now,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise OptimisticLockConflict(f"Checkpoint version {next_ver} written concurrently") from exc
                post_row = self.get_checkpoint_by_id(int(cur.lastrowid))
                if post_row is None:  # pragma: no cover - defensive
                    raise RuntimeError("Newly inserted checkpoint disappeared from the ledger")
            else:
                post_row = latest

            payload = dict(response_payload)
            payload["rule_gen"] = rule_gen
            payload["status"] = BATCH_STATUS_SETTLED
            payload["settled"] = True
            payload["idempotent_replay"] = False
            payload["checkpoint_version"] = post_row.lock_version
            payload["checkpoint_id"] = post_row.checkpoint_id
            serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            self._conn.execute(
                "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, ?, ?)",
                (batch_id, payload_digest, rule_gen, post_row.checkpoint_id, serialized, now),
            )
            for shard_id in sorted(set(shard_ids)):
                self._conn.execute(
                    "INSERT OR IGNORE INTO shard_ledger (shard_id, batch_id, status, pre_checkpoint_id, "
                    "post_checkpoint_id, retract_reason, updated_at) VALUES (?, ?, 'ACTIVE', ?, ?, '', ?)",
                    (shard_id, batch_id, latest.checkpoint_id, post_row.checkpoint_id, now),
                )
            self._conn.execute(
                "UPDATE batch_assemblies SET status=?, settled_checkpoint_id=?, updated_at=? WHERE batch_id=?",
                (BATCH_STATUS_SETTLED, post_row.checkpoint_id, now, batch_id),
            )
            return payload, False, post_row

    def _require_assembly(self, batch_id: str) -> BatchAssemblyRow:
        assembly = self.get_batch_assembly(batch_id)
        if assembly is None:
            raise RuntimeError(f"Batch assembly '{batch_id}' vanished during staging")
        return assembly

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> SafetyRuleRow:
        return SafetyRuleRow(
            str(row["rule_gen"]), float(row["student_max_gust_kt"]), float(row["licensed_max_gust_kt"]),
            float(row["pro_swoop_max_gust_kt"]), int(row["lock_version"]), bool(row["is_active"]), int(row["updated_at"]),
        )

    @staticmethod
    def _row_to_assembly(row: sqlite3.Row) -> BatchAssemblyRow:
        return BatchAssemblyRow(
            str(row["batch_id"]), int(row["window_start_sec"]), int(row["window_end_sec"]),
            bool(row["window_unbounded"]), int(row["microbatch_size"]), bool(row["apply_training_step"]),
            (str(row["requested_rule_gen"]) if row["requested_rule_gen"] is not None else None),
            str(row["shard_ids_json"]), str(row["records_json"]), int(row["pre_checkpoint_id"]),
            str(row["status"]),
            (int(row["settled_checkpoint_id"]) if row["settled_checkpoint_id"] is not None else None),
            int(row["created_at"]), int(row["updated_at"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointRow:
        w = json.loads(str(row["weights_json"]))
        return CheckpointRow(
            int(row["checkpoint_id"]), str(row["rule_gen"]),
            (float(w[0]), float(w[1]), float(w[2]), float(w[3])), float(row["bias"]),
            int(row["step_count"]), int(row["lock_version"]), str(row["source_tag"]), int(row["created_at"]),
        )
