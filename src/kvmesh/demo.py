from kvmesh import (
    Backend,
    CacheIdentity,
    PrefixPredictor,
    PrefixRouter,
    Worker,
    WorkerCache,
)


def main() -> None:
    identity = CacheIdentity(
        model_id="example-model",
        tokenizer_id="example-tokenizer",
        kv_format="bf16",
        block_size=16,
    )
    sglang = Worker("node-a", Backend.SGLANG, WorkerCache(64))
    vllm = Worker("node-b", Backend.VLLM, WorkerCache(64))
    sglang.cache.put(identity, (11, 12))
    vllm.cache.put(identity, (11, 12, 13))

    decision = PrefixRouter([sglang, vllm]).route(identity, (11, 12, 13, 14))
    print(
        f"Routed to {decision.worker_id} ({decision.backend.value}); "
        f"reusing {decision.cached_tokens}/{decision.requested_tokens} tokens"
    )

    predictor = PrefixPredictor()
    predictor.observe((11, 12, 13, 14))
    predictor.observe((11, 12, 13, 14))
    continuation = predictor.prefetch(vllm.cache, identity, (11, 12, 13))
    print(f"Prefetched continuation: {continuation}")


if __name__ == "__main__":
    main()
