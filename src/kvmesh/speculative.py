from dataclasses import dataclass

from kvmesh.models import CacheIdentity


@dataclass(frozen=True)
class CacheSnapshot:
    identity: CacheIdentity
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class CacheAlignment:
    target: CacheSnapshot
    draft: CacheSnapshot
    accepted_tokens: int
    rejected_tokens: int


def align_speculative_caches(
    target: CacheSnapshot,
    draft: CacheSnapshot,
    proposed_token_ids: tuple[int, ...],
    accepted_tokens: int,
) -> CacheAlignment:
    if target.identity != draft.identity:
        raise ValueError("target and draft cache identities do not match")
    if target.token_ids != draft.token_ids:
        raise ValueError("target and draft cache prefixes are not aligned")
    if not 0 <= accepted_tokens <= len(proposed_token_ids):
        raise ValueError("accepted_tokens must be within the proposed token range")

    accepted = proposed_token_ids[:accepted_tokens]
    aligned_tokens = target.token_ids + accepted
    return CacheAlignment(
        target=CacheSnapshot(target.identity, aligned_tokens),
        draft=CacheSnapshot(draft.identity, aligned_tokens),
        accepted_tokens=accepted_tokens,
        rejected_tokens=len(proposed_token_ids) - accepted_tokens,
    )
