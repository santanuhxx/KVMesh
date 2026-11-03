from dataclasses import dataclass

from kvmesh.cache import PrefixKey
from kvmesh.models import Backend, CacheIdentity, Worker


class NoAvailableWorkerError(RuntimeError):
    pass


@dataclass(frozen=True)
class RouteDecision:
    worker_id: str
    backend: Backend
    cached_tokens: int
    requested_tokens: int

    @property
    def cache_hit(self) -> bool:
        return self.cached_tokens > 0


class PrefixRouter:
    def __init__(self, workers: list[Worker]) -> None:
        if not workers:
            raise ValueError("at least one worker is required")
        worker_ids = [worker.worker_id for worker in workers]
        if len(set(worker_ids)) != len(worker_ids):
            raise ValueError("worker IDs must be unique")
        self._workers = tuple(workers)

    def route(
        self, identity: CacheIdentity, token_ids: tuple[int, ...]
    ) -> RouteDecision:
        candidates: list[
            tuple[int, int, str, Worker, PrefixKey | None]
        ] = []
        for worker in self._workers:
            if not worker.healthy:
                continue
            key = worker.cache.longest_cached_prefix(identity, token_ids)
            cached_tokens = len(key.token_ids) if key is not None else 0
            candidates.append(
                (cached_tokens, -worker.active_requests, worker.worker_id, worker, key)
            )

        if not candidates:
            raise NoAvailableWorkerError("no healthy workers are available")

        cached_tokens, _, _, worker, key = min(
            candidates, key=lambda item: (-item[0], -item[1], item[2])
        )
        if key is not None:
            worker.cache.record_hit(key)
        return RouteDecision(
            worker_id=worker.worker_id,
            backend=worker.backend,
            cached_tokens=cached_tokens,
            requested_tokens=len(token_ids),
        )
