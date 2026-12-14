"""Checkpoint branch resolution to immutable commits (no model imports)."""


def _with_retries(call, *, attempts=5, base_delay=2.0):
    """Retry an HF Hub call on transient network errors with exponential backoff.

    A single RemoteDisconnected/ConnectionError otherwise kills a multi-day sweep
    (see job 1417513). Only connection-level failures are retried; ValueError and
    other logic errors propagate immediately.
    """
    import time
    from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout
    from huggingface_hub.utils import HfHubHTTPError
    transient = (ConnectionError, Timeout, ChunkedEncodingError, HfHubHTTPError)
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except transient as exc:
            if attempt == attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(f"HF Hub call failed ({type(exc).__name__}); retry {attempt}/{attempts - 1} in {delay:.0f}s")
            time.sleep(delay)


def branches(model_id):
    from huggingface_hub import HfApi
    refs = _with_retries(lambda: HfApi().list_repo_refs(model_id))
    return {ref.name: ref.target_commit for ref in refs.branches}


def resolve_revisions(model_id, checkpoints):
    available = branches(model_id)
    missing = [c for c in checkpoints if c not in available]
    if missing:
        raise ValueError(f"{model_id} lacks checkpoint branches: {missing}")
    return {c: available[c] for c in checkpoints}


def evict(cache_dir, revisions, job):
    """Delete downloaded snapshots for revisions (bounded checkpoint storage)."""
    from huggingface_hub import scan_cache_dir
    info = scan_cache_dir(cache_dir)
    strategy = info.delete_revisions(*revisions)
    job.event("checkpoint_cache_evicted", revisions=list(revisions), freed_bytes=strategy.expected_freed_size)
    strategy.execute()


def download_patterns(model_id, revision):
    """Config/tokenizer files plus one weight format: safetensors when present (what the loader
    uses), otherwise the PyTorch .bin files (single file or shards)."""
    from huggingface_hub import HfApi
    info = _with_retries(lambda: HfApi().model_info(model_id, revision=revision))
    files = [s.rfilename for s in info.siblings]
    safetensors = [f for f in files if f.endswith(".safetensors")]
    weights = safetensors or [f for f in files if f.endswith(".bin")]
    if not weights:
        raise ValueError(f"{model_id}@{revision} has no weight files")
    return ["*.json", "*.txt", *weights]


def prefetch(model_id, revision, cache_dir, workers=8):
    """Download one checkpoint into the shared cache (safe to run while another checkpoint computes)."""
    import time
    from huggingface_hub import snapshot_download
    started = time.perf_counter()
    patterns = download_patterns(model_id, revision)
    _with_retries(lambda: snapshot_download(model_id, revision=revision, cache_dir=cache_dir,
                                            allow_patterns=patterns, max_workers=workers))
    return time.perf_counter() - started
