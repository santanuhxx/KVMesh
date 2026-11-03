from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kvmesh.cache import WorkerCache


class Backend(str, Enum):
    SGLANG = "sglang"
    VLLM = "vllm"


@dataclass(frozen=True)
class CacheIdentity:
    model_id: str
    tokenizer_id: str
    kv_format: str
    block_size: int

    def __post_init__(self) -> None:
        if not self.model_id or not self.tokenizer_id or not self.kv_format:
            raise ValueError("model_id, tokenizer_id, and kv_format must be non-empty")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")


@dataclass
class Worker:
    worker_id: str
    backend: Backend
    cache: "WorkerCache"
    active_requests: int = 0
    healthy: bool = True

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise ValueError("worker_id must be non-empty")
        if self.active_requests < 0:
            raise ValueError("active_requests cannot be negative")
