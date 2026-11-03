# KVMesh

KVMesh is an early, backend-neutral control-plane prototype for coordinating
prefix KV-cache reuse across SGLang and vLLM workers.

## What works today

- **Distributed prefix routing:** chooses a healthy worker with the longest
  compatible cached prefix, then uses active request count and worker ID as
  deterministic tie-breakers.
- **Speculative cache alignment:** checks cache identity and shared-prefix
  agreement, then advances both snapshots by the accepted draft tokens only.
- **Cache eviction and predictive prefetch:** bounds each simulated worker
  cache, favors recently useful entries, and learns likely token continuations
  from repeated prefixes.
- **Runnable simulation:** all behavior runs locally with the Python standard
  library; no GPU or inference server is needed.

The current cache stores **metadata and token IDs only**. It does not move real
KV tensors, connect to either inference server, or claim that arbitrary
SGLang/vLLM cache layouts are interchangeable. Sharing is allowed only when
the caller supplies an identical model, tokenizer, KV format, and block size.

## Run

```bash
python -m unittest discover -s tests -v
PYTHONPATH=src python -m kvmesh.demo
```

## First implementation boundary

The prototype gives us a testable policy layer before introducing network and
GPU complexity. Next steps are to define a versioned worker protocol, add
backend-specific capability reporting, and validate physical KV transfer and
alignment against pinned SGLang/vLLM versions. Prefetching prompt-derived data
also needs an explicit tenant/privacy policy before it is used with real
traffic.
