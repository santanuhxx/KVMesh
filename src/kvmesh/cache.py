from dataclasses import dataclass

from kvmesh.models import CacheIdentity


@dataclass(frozen=True)
class PrefixKey:
    identity: CacheIdentity
    token_ids: tuple[int, ...]


@dataclass
class CacheEntry:
    key: PrefixKey
    last_access: int
    hit_count: int = 0
    prefetched: bool = False


class WorkerCache:
    def __init__(self, capacity_tokens: int) -> None:
        if capacity_tokens <= 0:
            raise ValueError("capacity_tokens must be positive")
        self.capacity_tokens = capacity_tokens
        self._entries: dict[PrefixKey, CacheEntry] = {}
        self._used_tokens = 0
        self._clock = 0

    @property
    def used_tokens(self) -> int:
        return self._used_tokens

    def put(
        self,
        identity: CacheIdentity,
        token_ids: tuple[int, ...],
        *,
        prefetched: bool = False,
    ) -> tuple[PrefixKey, ...]:
        if not token_ids:
            raise ValueError("cannot cache an empty prefix")
        if len(token_ids) > self.capacity_tokens:
            raise ValueError("prefix is larger than cache capacity")

        key = PrefixKey(identity, token_ids)
        self._clock += 1
        existing = self._entries.get(key)
        if existing is not None:
            existing.last_access = self._clock
            existing.prefetched = existing.prefetched or prefetched
            return ()

        evicted: list[PrefixKey] = []
        while self._used_tokens + len(token_ids) > self.capacity_tokens:
            victim = min(self._entries.values(), key=self._eviction_score)
            del self._entries[victim.key]
            self._used_tokens -= len(victim.key.token_ids)
            evicted.append(victim.key)

        self._entries[key] = CacheEntry(
            key=key,
            last_access=self._clock,
            prefetched=prefetched,
        )
        self._used_tokens += len(token_ids)
        return tuple(evicted)

    def longest_cached_prefix(
        self, identity: CacheIdentity, token_ids: tuple[int, ...]
    ) -> PrefixKey | None:
        for length in range(len(token_ids), 0, -1):
            key = PrefixKey(identity, token_ids[:length])
            if key in self._entries:
                return key
        return None

    def record_hit(self, key: PrefixKey) -> None:
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError("cache entry no longer exists")
        self._clock += 1
        entry.last_access = self._clock
        entry.hit_count += 1

    def _eviction_score(self, entry: CacheEntry) -> float:
        age = self._clock - entry.last_access
        prediction_bonus = 1.0 if entry.prefetched else 0.0
        return (entry.hit_count + 1 + prediction_bonus) / (age + 1)
