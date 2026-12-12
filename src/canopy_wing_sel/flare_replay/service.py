"""Verification harness for five-state parity, pre/post reconciliation, and O(N) benchmarks."""

from __future__ import annotations

import json
import math
import random
import time
import tracemalloc
from typing import Sequence

from canopy_wing_sel.chute_fold.service import (
    fold_exact_channel, fold_microbatch_sequence, fold_vector_shard, merge_shard_aggregates,
)
from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import ingest_dropzone_batch, partition_by_airspace_shard
from canopy_wing_sel.gust_fence.contracts import (
    CLEARANCE_PRESERVED_TAIL, CLEARANCE_QUARANTINED, GustEnvelopePolicy,
)
from canopy_wing_sel.gust_fence.service import evaluate_batch_fence
from canopy_wing_sel.pipeline import DropzoneSelectionPipeline
from canopy_wing_sel.rigging_store.contracts import OptimisticLockConflict, UnknownRuleGenerationError
from canopy_wing_sel.rigging_store.service import RiggingLedgerStore
from canopy_wing_sel.wind_rescale.service import fit_wind_profile, rescale_slot_batch
from canopy_wing_sel.wing_ranker.service import CanopyRankerEngine

from .contracts import (
    BatchLifecycleReport, BenchmarkMetrics, FaultReplaySummary, FiveStateParityReport,
    ModeRunDigest, PrePostReconciliation,
)

BASE_WINDOW_START = 1700000000
BASE_WINDOW_END = 1700000300

CANOPY_PRESETS = (
    ("NAV-260", "STUDENT", 260.0, 2.05, 195.0, 15),
    ("SIL-190", "LICENSE_A", 190.0, 2.28, 198.0, 85),
    ("SAB-150", "LICENSE_B", 150.0, 2.48, 205.0, 240),
    ("KAT-120", "LICENSE_D", 120.0, 2.66, 208.0, 460),
    ("VLX-096", "PRO_SWOOP", 96.0, 2.84, 212.0, 920),
)


def generate_synthetic_sorties(count: int = 36, seed: int = 1425, include_anomalies: bool = True) -> list[CanopySortieRecord]:
    """Generate reproducible multi-airspace dropzone canopy telemetry records."""
    rng = random.Random(seed)
    dropzones, shards = ("DZ-NORTH", "DZ-COAST", "DZ-VALLEY"), ("SHARD-N1", "SHARD-C2", "SHARD-V3")
    records: list[CanopySortieRecord] = []
    for idx in range(count):
        sku, tier, area, ar, base_wt, base_jumps = CANOPY_PRESETS[idx % len(CANOPY_PRESETS)]
        wind = round(7.0 + rng.uniform(0.5, 6.5), 3)
        gust = round(wind + rng.uniform(1.0, 5.0), 3)
        shear = round(rng.uniform(3.0, 11.5), 3)
        records.append(CanopySortieRecord(
            f"SORTIE-{idx:04d}", dropzones[idx % 3], shards[idx % 3], idx % 12,
            BASE_WINDOW_START + (idx * 7) % (BASE_WINDOW_END - BASE_WINDOW_START),
            sku, tier, base_jumps + (idx % 30), round(base_wt + rng.uniform(-12.0, 14.0), 3),
            area, ar, wind, gust, shear, False, False, round(0.4 + 0.1 * (idx % 5) - 0.02 * gust, 4),
        ))
    if include_anomalies:
        records.extend([
            CanopySortieRecord("SORTIE-PAD-1", "DZ-NORTH", "SHARD-N1", 99, BASE_WINDOW_START + 20, "NAV-260", "STUDENT", 0, 0.0, 260.0, 2.05, 0.0, 0.0, 0.0, is_padding=True),
            CanopySortieRecord("SORTIE-EDGE-END", "DZ-COAST", "SHARD-C2", 98, BASE_WINDOW_END, "SAB-150", "LICENSE_B", 220, 200.0, 150.0, 2.48, 9.0, 12.0, 5.0),
            CanopySortieRecord("SORTIE-SPIKE-1", "DZ-COAST", "SHARD-SPIKE", 1, BASE_WINDOW_START + 45, "SIL-190", "LICENSE_A", 70, 190.0, 190.0, 2.28, 8.0, 48.0, 38.0),
        ])
    return records


def _execute_mode(
    mode_name: str, records: Sequence[CanopySortieRecord], window: DropzoneWindowSpec,
    policy: GustEnvelopePolicy, microbatch_size: int, by_shard: bool = False,
) -> ModeRunDigest:
    plan = ingest_dropzone_batch(records, window=window, microbatch_size=microbatch_size)
    rev = f"rev-{policy.rule_gen}"
    profile = fit_wind_profile(plan.slots, profile_rev=rev)
    vectors = rescale_slot_batch(plan.slots, profile, expected_rev=rev)
    decisions, fence_weights, _ = evaluate_batch_fence(vectors, policy)
    vec_by_key = {v.canonical_key: v for v in vectors}

    if by_shard:
        shard_groups = partition_by_airspace_shard(plan.slots)
        partials = [
            fold_vector_shard([vec_by_key[s.canonical_key] for s in s_slots], shard_label=sid, sample_weights=fence_weights)
            for sid, s_slots in shard_groups.items()
        ]
        aggregate = merge_shard_aggregates(partials, merged_label="SHARDED")
        grad_batches = [[vec_by_key[s.canonical_key] for s in s_slots] for s_slots in shard_groups.values()]
    else:
        grad_batches = [[vec_by_key[s.canonical_key] for s in mb.slots] for mb in plan.microbatches]
        aggregate = fold_microbatch_sequence(grad_batches, sample_weights=fence_weights)

    ranker = CanopyRankerEngine(rule_gen=policy.rule_gen)
    for mb_vecs in grad_batches:
        ranker.accumulate_microbatch(mb_vecs, fence_weights=fence_weights, rule_gen=policy.rule_gen)
    ranker.commit_accumulated_step()
    ranked = ranker.rank_candidates(vectors, decisions, aggregate=aggregate)
    gust_sum = aggregate.raw_summaries()[1]
    return ModeRunDigest(
        mode_name, aggregate.active_count, tuple(c.canopy_sku for c in ranked),
        {c.canopy_sku: c.score for c in ranked}, gust_sum.mean, gust_sum.variance, ranker.snapshot().weights,
    )


def run_five_state_parity(
    records: Sequence[CanopySortieRecord] | None = None,
    window: DropzoneWindowSpec | None = None,
    policy: GustEnvelopePolicy | None = None,
) -> FiveStateParityReport:
    """Verify exact equivalence across single, micro-batch, full-batch, reversed, and sharded modes."""
    dataset = list(records) if records is not None else generate_synthetic_sorties(count=30)
    win, pol, rev_data = window or DropzoneWindowSpec(BASE_WINDOW_START, BASE_WINDOW_END), policy or GustEnvelopePolicy(), list(reversed(dataset))
    modes = (
        _execute_mode("single_record", dataset, win, pol, microbatch_size=1),
        _execute_mode("microbatch_4", dataset, win, pol, microbatch_size=4),
        _execute_mode("full_batch", dataset, win, pol, microbatch_size=max(1, len(dataset))),
        _execute_mode("reversed_order", rev_data, win, pol, microbatch_size=5),
        _execute_mode("sharded_airspace", rev_data, win, pol, microbatch_size=3, by_shard=True),
    )
    ref = modes[0]
    order_exact = all(m.ranked_skus == ref.ranked_skus for m in modes[1:])
    max_s = max((abs(m.scores_by_sku.get(k, 0.0) - v) for m in modes[1:] for k, v in ref.scores_by_sku.items()), default=0.0)
    max_m = max((abs(m.gust_mean - ref.gust_mean) for m in modes[1:]), default=0.0)
    max_v = max((abs(m.gust_variance - ref.gust_variance) for m in modes[1:]), default=0.0)
    max_w = max((abs(m.weights_after_step[i] - ref.weights_after_step[i]) for m in modes[1:] for i in range(4)), default=0.0)
    passed = order_exact and max(max_s, max_m, max_v, max_w) <= 1e-12
    return FiveStateParityReport(modes, order_exact, max_s, max_m, max_v, max_w, passed)


def reconcile_pre_post_batches(
    records: Sequence[CanopySortieRecord] | None = None,
    window: DropzoneWindowSpec | None = None,
    policy: GustEnvelopePolicy | None = None,
) -> PrePostReconciliation:
    """Compare pre-batch single-item run against post-batch micro-batch aggregated ranking."""
    dataset = list(records) if records is not None else generate_synthetic_sorties(count=25)
    win, pol = window or DropzoneWindowSpec(BASE_WINDOW_START, BASE_WINDOW_END), policy or GustEnvelopePolicy()
    pre = _execute_mode("pre_batch_single", dataset, win, pol, microbatch_size=1)
    post = _execute_mode("post_batch_micro", dataset, win, pol, microbatch_size=6)
    max_res = max((abs(pre.scores_by_sku[s] - post.scores_by_sku.get(s, 0.0)) for s in pre.scores_by_sku), default=0.0)
    same = pre.ranked_skus == post.ranked_skus
    return PrePostReconciliation(pre.ranked_skus, post.ranked_skus, same, max_res, same and max_res <= 1e-12)


def run_throughput_benchmark(loads: int = 600, batch_size: int = 40) -> BenchmarkMetrics:
    """Benchmark O(N) ingestion, scaling, fencing, exact folding, and ranking throughput."""
    if loads <= 0 or batch_size <= 0:
        raise ValueError("loads and batch_size must be positive")
    dataset = generate_synthetic_sorties(count=loads, seed=2026, include_anomalies=False)
    win = DropzoneWindowSpec(BASE_WINDOW_START, BASE_WINDOW_END, allow_unbounded=True)
    pol, ranker = GustEnvelopePolicy(), CanopyRankerEngine()

    tracemalloc.start()
    t0, latencies_ms, processed = time.perf_counter(), [], 0
    for offset in range(0, len(dataset), batch_size):
        chunk, b0 = dataset[offset : offset + batch_size], time.perf_counter()
        plan = ingest_dropzone_batch(chunk, window=win, microbatch_size=batch_size)
        vecs = rescale_slot_batch(plan.slots, fit_wind_profile(plan.slots, "bench-r1"), expected_rev="bench-r1")
        decisions, f_weights, _ = evaluate_batch_fence(vecs, pol)
        agg = fold_vector_shard(vecs, shard_label=f"BENCH-{offset}", sample_weights=f_weights)
        ranker.rank_candidates(vecs, decisions, aggregate=agg)
        latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        processed += len(chunk)

    elapsed = max(1e-6, time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    latencies_ms.sort()
    p95_idx = min(len(latencies_ms) - 1, max(0, int(math.ceil(0.95 * len(latencies_ms))) - 1))
    return BenchmarkMetrics(
        processed, batch_size, len(latencies_ms), round(elapsed, 6),
        round(processed / elapsed, 2), round(latencies_ms[p95_idx], 4), round(peak_bytes / 1024.0, 2),
    )


def _mode_signature(payload: dict) -> str:
    return json.dumps(
        {
            "rule_gen": payload.get("rule_gen"),
            "intake": payload.get("intake"),
            "aggregate": payload.get("aggregate"),
            "fence_summary": payload.get("fence_summary"),
            "ranked_candidates": payload.get("ranked_candidates"),
            "training_step_audit": payload.get("training_step_audit"),
        },
        ensure_ascii=False, sort_keys=True,
    )


def _whole_batch_settlement(records: Sequence[CanopySortieRecord]) -> dict:
    pipeline = DropzoneSelectionPipeline(":memory:")
    try:
        return pipeline.rank_batch(
            records, "lifecycle-whole", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=4, apply_training_step=True,
        )
    finally:
        pipeline.close()


def run_batch_lifecycle_checks(records: Sequence[CanopySortieRecord] | None = None) -> BatchLifecycleReport:
    """Verify split delivery, restart resume, rule adjudication, and write-conflict recovery."""
    import tempfile

    dataset = list(records) if records is not None else generate_synthetic_sorties(count=24, seed=1425)
    whole = _whole_batch_settlement(dataset)
    expected_signature = _mode_signature(whole)

    by_shard: dict[str, list[CanopySortieRecord]] = {}
    for rec in dataset:
        by_shard.setdefault(rec.shard_id, []).append(rec)
    all_shards = sorted(by_shard)

    # 1) Same round of wind telemetry delivered shard-by-shard, out of order.
    split_pipeline = DropzoneSelectionPipeline(":memory:")
    try:
        ordered = list(reversed(all_shards))
        split_result: dict = {}
        prompt_settlement = False
        for shard_id in ordered[:-1]:
            staged = split_pipeline.rank_batch(
                by_shard[shard_id], "lifecycle-split", BASE_WINDOW_START, BASE_WINDOW_END,
                microbatch_size=4, apply_training_step=True, expected_shard_ids=all_shards,
            )
            if staged.get("settled") or split_pipeline.store.lookup_receipt("lifecycle-split") is not None:
                prompt_settlement = True
        split_result = split_pipeline.rank_batch(
            by_shard[ordered[-1]], "lifecycle-split", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=4, apply_training_step=True, expected_shard_ids=all_shards,
        )
        split_ok = (
            not prompt_settlement
            and split_result.get("settled") is True
            and _mode_signature(split_result) == expected_signature
        )
    finally:
        split_pipeline.close()

    # 2) Process restart between deliveries resumes from the persisted assembly.
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = f"{tmpdir}/resume.sqlite3"
        first = DropzoneSelectionPipeline(db_path)
        try:
            for shard_id in all_shards[:2]:
                first.rank_batch(
                    by_shard[shard_id], "lifecycle-resume", BASE_WINDOW_START, BASE_WINDOW_END,
                    microbatch_size=4, apply_training_step=True, expected_shard_ids=all_shards,
                )
            open_before = first.store.get_overview().open_batches
        finally:
            first.close()
        second = DropzoneSelectionPipeline(db_path)
        try:
            open_after = second.store.get_overview().open_batches
            resumed: dict = {}
            for shard_id in all_shards[2:]:
                resumed = second.rank_batch(
                    by_shard[shard_id], "lifecycle-resume", BASE_WINDOW_START, BASE_WINDOW_END,
                    microbatch_size=4, apply_training_step=True, expected_shard_ids=all_shards,
                )
            resume_ok = (
                open_before == ("lifecycle-resume",) and open_after == open_before
                and resumed.get("settled") is True
                and _mode_signature(resumed) == expected_signature
            )
        finally:
            second.close()

    # 3) An unregistered rule generation can never be trained or booked.
    unregistered_pipeline = DropzoneSelectionPipeline(":memory:")
    try:
        try:
            unregistered_pipeline.rank_batch(
                dataset, "lifecycle-rogue", rule_gen="dz-safety-2099-rogue",
                microbatch_size=4, apply_training_step=True,
            )
            unregistered_rejected = False
        except UnknownRuleGenerationError:
            unregistered_rejected = True
        base_ckpt = unregistered_pipeline.store.get_latest_checkpoint()
        unregistered_rejected = unregistered_rejected and (
            unregistered_pipeline.store.lookup_receipt("lifecycle-rogue") is None
            and base_ckpt.step_count == 0
        )
    finally:
        unregistered_pipeline.close()

    # 4) A concurrent rule upgrade between staged deliveries settles one registered generation.
    upgrade_pipeline = DropzoneSelectionPipeline(":memory:")
    try:
        upgrade_pipeline.rank_batch(
            by_shard[all_shards[0]], "lifecycle-upgrade", BASE_WINDOW_START, BASE_WINDOW_END,
            rule_gen="dz-safety-2026-r1", microbatch_size=4, apply_training_step=True,
            expected_shard_ids=all_shards,
        )
        upgrade_pipeline.upgrade_safety_rule("dz-safety-2026-r2", 12.0, 22.0, 26.0, expected_version=1)
        upgraded: dict = {}
        for shard_id in all_shards[1:]:
            upgraded = upgrade_pipeline.rank_batch(
                by_shard[shard_id], "lifecycle-upgrade", BASE_WINDOW_START, BASE_WINDOW_END,
                rule_gen="dz-safety-2026-r1", microbatch_size=4, apply_training_step=True,
                expected_shard_ids=all_shards,
            )
        snapshot_gen = upgrade_pipeline.ranker.snapshot().rule_gen
        checkpoint_gen = upgrade_pipeline.store.get_latest_checkpoint().rule_gen
        candidate_gens = {c["rule_gen"] for c in upgraded.get("ranked_candidates", [])}
        single_generation = (
            upgraded.get("settled") is True
            and upgraded.get("rule_gen") == "dz-safety-2026-r2"
            and snapshot_gen == upgraded.get("rule_gen")
            and checkpoint_gen == upgraded.get("rule_gen")
            and candidate_gens == {upgraded.get("rule_gen")}
        )
    finally:
        upgrade_pipeline.close()

    # 5) A lost write race discards the uncommitted step; the next batch restarts from the
    #    last successfully settled snapshot.
    conflict_pipeline = DropzoneSelectionPipeline(":memory:")
    try:
        original_evaluate = conflict_pipeline._evaluate_assembly

        def race_and_evaluate(assembly, rule_gen, apply_training_step):
            evaluation = original_evaluate(assembly, rule_gen, apply_training_step)
            latest = conflict_pipeline.store.get_latest_checkpoint()
            conflict_pipeline.store.save_checkpoint(
                latest.rule_gen, (0.9, -0.9, -0.9, 0.9), 1.1, 99, latest.lock_version, "racing-writer",
            )
            return evaluation

        conflict_pipeline._evaluate_assembly = race_and_evaluate  # type: ignore[method-assign]
        conflict_raised = False
        try:
            conflict_pipeline.rank_batch(
                dataset, "lifecycle-conflict", BASE_WINDOW_START, BASE_WINDOW_END,
                microbatch_size=4, apply_training_step=True,
            )
        except OptimisticLockConflict:
            conflict_raised = True
        conflict_pipeline._evaluate_assembly = original_evaluate  # type: ignore[method-assign]
        success = conflict_pipeline.store.get_latest_checkpoint()
        ranker_after_conflict = conflict_pipeline.ranker.snapshot()
        followed_success = (
            ranker_after_conflict.weights == success.weights
            and ranker_after_conflict.step_count == success.step_count
            and conflict_pipeline.store.lookup_receipt("lifecycle-conflict") is None
        )
        next_batch = conflict_pipeline.rank_batch(
            dataset, "lifecycle-conflict-next", BASE_WINDOW_START, BASE_WINDOW_END,
            microbatch_size=4, apply_training_step=True,
        )
        reference = DropzoneSelectionPipeline(":memory:")
        try:
            fresh = reference.store.get_latest_checkpoint()
            reference.store.save_checkpoint(
                success.rule_gen, success.weights, success.bias, success.step_count,
                fresh.lock_version, "same-start",
            )
            expected_next = reference.rank_batch(
                dataset, "lifecycle-conflict-next", BASE_WINDOW_START, BASE_WINDOW_END,
                microbatch_size=4, apply_training_step=True,
            )
            continued_from_success = _mode_signature(next_batch) == _mode_signature(expected_next)
        finally:
            reference.close()
        conflict_ok = conflict_raised and followed_success and continued_from_success
    finally:
        conflict_pipeline.close()

    return BatchLifecycleReport(
        split_delivery_matches_whole_batch=split_ok,
        restart_resume_matches_whole_batch=resume_ok,
        unregistered_rule_rejected=unregistered_rejected,
        settlement_rule_single_generation=single_generation,
        write_conflict_restarts_from_last_success=conflict_ok,
    )


def run_full_fault_replay() -> FaultReplaySummary:
    """Execute complete suite of numerical alignment, anomaly, rule-switch, and rollback checks."""
    parity, reconcile = run_five_state_parity(), reconcile_pre_post_batches()
    base = 1_000_000_000.0
    offset_err = abs(fold_exact_channel("offset_gust", [(base + d, 1.0) for d in (0.0, 1.0, 2.0, 3.0)]).to_summary().variance - 1.25)

    win, pol = DropzoneWindowSpec(BASE_WINDOW_START, BASE_WINDOW_END), GustEnvelopePolicy()
    ext_recs = [
        CanopySortieRecord(f"EXT-{i}", "DZ-EXT", "SHARD-EXT", i, BASE_WINDOW_START + 10 + i, "SAB-150", "LICENSE_B", 200, 200.0, 150.0, 1e-120 * (i + 1), 5.0, 1e120 * (1.0 + 0.1 * i), 5.0)
        for i in range(3)
    ]
    ext_plan = ingest_dropzone_batch(ext_recs, win, microbatch_size=3)
    ext_vecs = rescale_slot_batch(ext_plan.slots, fit_wind_profile(ext_plan.slots, "ext-r1"), expected_rev="ext-r1")
    extreme_finite = all(math.isfinite(val) for v in ext_vecs for val in v.scaled_features)

    plan = ingest_dropzone_batch(generate_synthetic_sorties(count=10, include_anomalies=True), win, microbatch_size=5)
    vecs = rescale_slot_batch(plan.slots, fit_wind_profile(plan.slots, "fence-r1"), expected_rev="fence-r1")
    decisions, f_weights, _ = evaluate_batch_fence(vecs, pol)
    spike_tail_ok = any(d.sortie_id == "SORTIE-SPIKE-1" and d.clearance == CLEARANCE_QUARANTINED for d in decisions) and any(
        d.clearance == CLEARANCE_PRESERVED_TAIL for d in decisions
    )

    ranker = CanopyRankerEngine(rule_gen="dz-safety-2026-r1")
    ranker.accumulate_microbatch(vecs, f_weights, "dz-safety-2026-r1")
    audit = ranker.switch_rule_generation("dz-safety-2026-r2")
    rule_reset_ok = audit.discarded_pending_samples > 0 and ranker.snapshot().pending_accum_samples == 0

    store = RiggingLedgerStore(":memory:")
    try:
        stale_rejected = False
        try:
            store.register_or_upgrade_rule("dz-safety-2026-r2", 12.0, 22.0, 26.0, expected_version=99)
        except OptimisticLockConflict:
            stale_rejected = True
        pre = store.get_latest_checkpoint()
        post = store.save_checkpoint(pre.rule_gen, (0.5, -0.3, -0.2, 0.3), 0.6, 1, pre.lock_version, "late-shard")
        store.commit_batch_receipt("replay-b1", "digest-1", pre.rule_gen, {"ok": True}, ["SHARD-LATE"], pre.checkpoint_id, post.checkpoint_id)
        retract = store.retract_airspace_shard("SHARD-LATE", reason="mast_calibration_drift")
        retract_ok = retract.restored_from_checkpoint_id == pre.checkpoint_id and store.get_latest_checkpoint().weights == pre.weights
    finally:
        store.close()

    lifecycle = run_batch_lifecycle_checks()
    all_ok = all((
        parity.passed, reconcile.reconciled, offset_err <= 1e-12, extreme_finite, spike_tail_ok,
        rule_reset_ok, stale_rejected, retract_ok, lifecycle.passed,
    ))
    return FaultReplaySummary(
        parity, reconcile, offset_err, extreme_finite, spike_tail_ok, rule_reset_ok,
        stale_rejected, retract_ok, lifecycle, all_ok,
    )
