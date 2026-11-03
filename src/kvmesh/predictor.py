from collections import Counter, defaultdict

from kvmesh.cache import WorkerCache
from kvmesh.models import CacheIdentity


class PrefixPredictor:
    def __init__(self, min_observations: int = 2) -> None:
        if min_observations <= 0:
            raise ValueError("min_observations must be positive")
        self.min_observations = min_observations
        self._next_tokens: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)

    def observe(self, token_ids: tuple[int, ...]) -> None:
        for index, token_id in enumerate(token_ids):
            self._next_tokens[token_ids[:index]][token_id] += 1

    def predict(
        self,
        prefix: tuple[int, ...],
        *,
        max_tokens: int = 8,
        min_probability: float = 0.5,
    ) -> tuple[int, ...]:
        if max_tokens < 0:
            raise ValueError("max_tokens cannot be negative")
        if not 0 <= min_probability <= 1:
            raise ValueError("min_probability must be between 0 and 1")

        predicted: list[int] = []
        current = prefix
        for _ in range(max_tokens):
            observations = self._next_tokens.get(current)
            if not observations:
                break
            token_id, count = min(
                observations.items(), key=lambda item: (-item[1], item[0])
            )
            total = sum(observations.values())
            if count < self.min_observations or count / total < min_probability:
                break
            predicted.append(token_id)
            current += (token_id,)
        return tuple(predicted)

    def prefetch(
        self,
        cache: WorkerCache,
        identity: CacheIdentity,
        prefix: tuple[int, ...],
        *,
        max_tokens: int = 8,
        min_probability: float = 0.5,
    ) -> tuple[int, ...]:
        continuation = self.predict(
            prefix,
            max_tokens=max_tokens,
            min_probability=min_probability,
        )
        if continuation:
            cache.put(identity, prefix + continuation, prefetched=True)
        return continuation
