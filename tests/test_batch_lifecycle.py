"""Unit tests for split delivery assembly, adjudicated settlement, and conflict recovery."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from canopy_wing_sel.flare_replay.service import BASE_WINDOW_END, BASE_WINDOW_START, generate_synthetic_sorties
from canopy_wing_sel.pipeline import DropzoneSelectionPipeline
from canopy_wing_sel.rigging_store.contracts import OptimisticLockConflict, UnknownRuleGenerationError


def _split_by_shard(records):
    grouped: dict[str, list] = {}
    for record in records:
        grouped.setdefault(record.shard_id, []).append(record)
    return grouped, sorted(grouped)


def _signature(payload: dict) -> str:
    return json.dumps(
        {
            "rule_gen": payload.get("rule_gen"),
            "intake": payload.get("intake"),
            "aggregate": payload.get("aggregate"),
            "fence_summary": payload.get("fence_summary"),
            "ranked_candidates": payload.get("ranked_candidates"),
            "training_step_audit": payload.get("training_step_audit"),
        },
        sort_keys=True,
    )


class TestBatchLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = generate_synthetic_sorties(count=24, seed=1425)
        cls.by_shard, cls.shards = _split_by_shard(cls.records)

    def _whole(self) -> dict:
        pipeline = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(pipeline.close)
        return pipeline.rank_batch(
            self.records, "whole", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=4, apply_training_step=True,
        )

    def test_split_out_of_order_delivery_equals_whole_batch(self) -> None:
        whole = self._whole()
        pipeline = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(pipeline.close)
        settled = None
        for shard_id in reversed(self.shards):
            payload = pipeline.rank_batch(
                self.by_shard[shard_id], "split", BASE_WINDOW_START, BASE_WINDOW_END,
                microbatch_size=4, apply_training_step=True, expected_shard_ids=self.shards,
            )
            if shard_id != self.shards[0]:
                self.assertFalse(payload["settled"])
                self.assertTrue(payload["missing_shard_ids"])
                self.assertIsNone(pipeline.store.lookup_receipt("split"))
            settled = payload
        self.assertTrue(settled["settled"])
        self.assertEqual(_signature(settled), _signature(whole))
        self.assertEqual(pipeline.ranker.snapshot().step_count, 1)

    def test_restart_resume_matches_whole_batch(self) -> None:
        whole = self._whole()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "resume.sqlite3"
            first = DropzoneSelectionPipeline(db_path)
            try:
                for shard_id in self.shards[:2]:
                    out = first.rank_batch(
                        self.by_shard[shard_id], "resume", BASE_WINDOW_START, BASE_WINDOW_END,
                        microbatch_size=4, apply_training_step=True, expected_shard_ids=self.shards,
                    )
                    self.assertFalse(out["settled"])
            finally:
                first.close()

            second = DropzoneSelectionPipeline(db_path)
            try:
                self.assertEqual(second.store.get_overview().open_batches, ("resume",))
                resumed = {}
                for shard_id in self.shards[2:]:
                    resumed = second.rank_batch(
                        self.by_shard[shard_id], "resume", BASE_WINDOW_START, BASE_WINDOW_END,
                        microbatch_size=4, apply_training_step=True, expected_shard_ids=self.shards,
                    )
                self.assertTrue(resumed["settled"])
                self.assertEqual(_signature(resumed), _signature(whole))
            finally:
                second.close()

    def test_unregistered_rule_is_rejected_without_ledger_side_effects(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(pipeline.close)
        baseline = pipeline.store.get_latest_checkpoint()
        with self.assertRaises(UnknownRuleGenerationError):
            pipeline.rank_batch(
                self.records, "rogue", rule_gen="dz-safety-2099-rogue",
                microbatch_size=4, apply_training_step=True,
            )
        self.assertIsNone(pipeline.store.lookup_receipt("rogue"))
        self.assertEqual(pipeline.store.get_latest_checkpoint().checkpoint_id, baseline.checkpoint_id)
        self.assertEqual(pipeline.ranker.snapshot().step_count, baseline.step_count)

    def test_concurrent_upgrade_settles_one_registered_generation(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(pipeline.close)
        pipeline.rank_batch(
            self.by_shard[self.shards[0]], "upgrade", rule_gen="dz-safety-2026-r1",
            microbatch_size=4, apply_training_step=True, expected_shard_ids=self.shards,
        )
        pipeline.upgrade_safety_rule("dz-safety-2026-r2", 12.0, 22.0, 26.0, expected_version=1)
        settled = {}
        for shard_id in self.shards[1:]:
            settled = pipeline.rank_batch(
                self.by_shard[shard_id], "upgrade", rule_gen="dz-safety-2026-r1",
                microbatch_size=4, apply_training_step=True, expected_shard_ids=self.shards,
            )
        self.assertTrue(settled["settled"])
        self.assertEqual(settled["rule_gen"], "dz-safety-2026-r2")
        self.assertEqual(pipeline.ranker.snapshot().rule_gen, "dz-safety-2026-r2")
        self.assertEqual(pipeline.store.get_latest_checkpoint().rule_gen, "dz-safety-2026-r2")
        self.assertEqual(
            {c["rule_gen"] for c in settled["ranked_candidates"]}, {"dz-safety-2026-r2"},
        )

    def test_settled_batch_rejects_differing_content(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(pipeline.close)
        pipeline.rank_batch(self.records, "guard", BASE_WINDOW_START, BASE_WINDOW_END, microbatch_size=4)
        replay = pipeline.rank_batch(
            self.records, "guard", BASE_WINDOW_START, BASE_WINDOW_END, microbatch_size=4,
        )
        self.assertTrue(replay["idempotent_replay"])
        with self.assertRaises(OptimisticLockConflict):
            pipeline.rank_batch(
                self.records, "guard", BASE_WINDOW_START, BASE_WINDOW_END,
                microbatch_size=4, apply_training_step=True,
            )

    def test_write_conflict_discards_uncommitted_step(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(pipeline.close)
        original_evaluate = pipeline._evaluate_assembly

        def race_and_evaluate(assembly, rule_gen, apply_training_step):
            result = original_evaluate(assembly, rule_gen, apply_training_step)
            latest = pipeline.store.get_latest_checkpoint()
            pipeline.store.save_checkpoint(
                latest.rule_gen, (0.9, -0.9, -0.9, 0.9), 1.1, 99, latest.lock_version, "racing-writer",
            )
            return result

        pipeline._evaluate_assembly = race_and_evaluate  # type: ignore[method-assign]
        with self.assertRaises(OptimisticLockConflict):
            pipeline.rank_batch(
                self.records, "conflict", BASE_WINDOW_START, BASE_WINDOW_END,
                microbatch_size=4, apply_training_step=True,
            )
        pipeline._evaluate_assembly = original_evaluate  # type: ignore[method-assign]
        success = pipeline.store.get_latest_checkpoint()
        snapshot = pipeline.ranker.snapshot()
        self.assertEqual(snapshot.weights, success.weights)
        self.assertEqual(snapshot.step_count, success.step_count)
        self.assertIsNone(pipeline.store.lookup_receipt("conflict"))

        next_batch = pipeline.rank_batch(
            self.records, "conflict-next", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=4, apply_training_step=True,
        )
        reference = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(reference.close)
        fresh = reference.store.get_latest_checkpoint()
        reference.store.save_checkpoint(
            success.rule_gen, success.weights, success.bias, success.step_count,
            fresh.lock_version, "same-start",
        )
        expected = reference.rank_batch(
            self.records, "conflict-next", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=4, apply_training_step=True,
        )
        self.assertEqual(_signature(next_batch), _signature(expected))

    def test_retried_settlement_reproduces_split_result(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        self.addCleanup(pipeline.close)
        for shard_id in self.shards[:-1]:
            pipeline.rank_batch(
                self.by_shard[shard_id], "retry", BASE_WINDOW_START, BASE_WINDOW_END,
                microbatch_size=3, apply_training_step=True, expected_shard_ids=self.shards,
            )
        last = self.shards[-1]
        first_settle = pipeline.rank_batch(
            self.by_shard[last], "retry", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=3, apply_training_step=True, expected_shard_ids=self.shards,
        )
        replay = pipeline.rank_batch(
            self.by_shard[last], "retry", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=3, apply_training_step=True, expected_shard_ids=self.shards,
        )
        self.assertTrue(first_settle["settled"])
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["checkpoint_version"], first_settle["checkpoint_version"])
        self.assertEqual(pipeline.store.get_overview().total_receipts, 1)


if __name__ == "__main__":
    unittest.main()
