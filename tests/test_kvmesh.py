import unittest

from kvmesh import (
    Backend,
    CacheIdentity,
    CacheSnapshot,
    NoAvailableWorkerError,
    PrefixPredictor,
    PrefixRouter,
    Worker,
    WorkerCache,
    align_speculative_caches,
)


class CacheAndRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.identity = CacheIdentity("model", "tokenizer", "bf16", 16)

    def test_router_picks_longest_compatible_prefix_across_backends(self) -> None:
        first = Worker("node-a", Backend.SGLANG, WorkerCache(32))
        second = Worker("node-b", Backend.VLLM, WorkerCache(32))
        first.cache.put(self.identity, (1, 2))
        second.cache.put(self.identity, (1, 2, 3))

        result = PrefixRouter([first, second]).route(
            self.identity, (1, 2, 3, 4)
        )

        self.assertEqual(result.worker_id, "node-b")
        self.assertEqual(result.cached_tokens, 3)
        self.assertTrue(result.cache_hit)

    def test_router_ignores_incompatible_or_unhealthy_workers(self) -> None:
        worker = Worker("node-a", Backend.SGLANG, WorkerCache(32), healthy=False)
        worker.cache.put(self.identity, (1, 2, 3))

        with self.assertRaises(NoAvailableWorkerError):
            PrefixRouter([worker]).route(self.identity, (1, 2, 3))

    def test_router_uses_load_then_stable_id_for_ties(self) -> None:
        busy = Worker("node-a", Backend.SGLANG, WorkerCache(32), active_requests=3)
        idle = Worker("node-b", Backend.VLLM, WorkerCache(32), active_requests=1)
        idle_tie = Worker(
            "node-c", Backend.SGLANG, WorkerCache(32), active_requests=1
        )
        for worker in (busy, idle, idle_tie):
            worker.cache.put(self.identity, (1, 2))

        result = PrefixRouter([busy, idle_tie, idle]).route(
            self.identity, (1, 2, 3)
        )

        self.assertEqual(result.worker_id, "node-b")

    def test_cache_evicts_least_useful_entry_and_stays_within_capacity(self) -> None:
        cache = WorkerCache(5)
        cache.put(self.identity, (1, 2))
        hot_key = cache.longest_cached_prefix(self.identity, (1, 2))
        assert hot_key is not None
        cache.record_hit(hot_key)
        cache.put(self.identity, (1, 2, 3))
        cold_key = cache.longest_cached_prefix(self.identity, (1, 2, 3))
        assert cold_key is not None

        evicted = cache.put(self.identity, (4, 5, 6))

        self.assertEqual(evicted, (cold_key,))
        self.assertIsNotNone(cache.longest_cached_prefix(self.identity, (1, 2)))
        self.assertEqual(cache.used_tokens, 5)

    def test_identity_mismatch_does_not_match_cached_prefix(self) -> None:
        cache = WorkerCache(16)
        cache.put(self.identity, (1, 2))
        other_identity = CacheIdentity("different-model", "tokenizer", "bf16", 16)

        self.assertIsNone(cache.longest_cached_prefix(other_identity, (1, 2)))


class SpeculativeAlignmentTests(unittest.TestCase):
    def test_only_accepted_draft_tokens_advance_both_caches(self) -> None:
        identity = CacheIdentity("model", "tokenizer", "bf16", 16)
        target = CacheSnapshot(identity, (1, 2))
        draft = CacheSnapshot(identity, (1, 2))

        result = align_speculative_caches(target, draft, (3, 4, 5), 2)

        self.assertEqual(result.target.token_ids, (1, 2, 3, 4))
        self.assertEqual(result.draft.token_ids, result.target.token_ids)
        self.assertEqual(result.rejected_tokens, 1)

    def test_alignment_rejects_mismatched_prefixes(self) -> None:
        identity = CacheIdentity("model", "tokenizer", "bf16", 16)

        with self.assertRaises(ValueError):
            align_speculative_caches(
                CacheSnapshot(identity, (1, 2)),
                CacheSnapshot(identity, (1, 3)),
                (4,),
                1,
            )

    def test_alignment_rejects_incompatible_cache_layouts(self) -> None:
        target_identity = CacheIdentity("model", "tokenizer", "bf16", 16)
        draft_identity = CacheIdentity("model", "tokenizer", "fp8", 16)

        with self.assertRaises(ValueError):
            align_speculative_caches(
                CacheSnapshot(target_identity, (1,)),
                CacheSnapshot(draft_identity, (1,)),
                (2,),
                0,
            )


class PredictivePrefetchTests(unittest.TestCase):
    def test_predictor_prefetches_repeated_continuation(self) -> None:
        identity = CacheIdentity("model", "tokenizer", "bf16", 16)
        cache = WorkerCache(32)
        predictor = PrefixPredictor(min_observations=2)
        predictor.observe((1, 2, 3))
        predictor.observe((1, 2, 3))

        result = predictor.prefetch(cache, identity, (1, 2))

        self.assertEqual(result, (3,))
        self.assertIsNotNone(cache.longest_cached_prefix(identity, (1, 2, 3)))

    def test_predictor_does_not_prefetch_rare_continuation(self) -> None:
        predictor = PrefixPredictor(min_observations=2)
        predictor.observe((1, 2))

        self.assertEqual(predictor.predict((1,)), ())


if __name__ == "__main__":
    unittest.main()
