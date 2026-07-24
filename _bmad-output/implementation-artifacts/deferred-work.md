# Deferred Work Ledger

## Story Completion Checklist

Before marking any story `done` in sprint-status, verify all of the following agree:

1. **Story record status** — the `Status:` field in the story `.md` file is `done`
2. **Test evidence** — all tests pass (`uv run pytest tests/ -v`), test count matches or exceeds the completion notes
3. **Review findings** — all `[Patch]` findings are marked `[x]`; any `[Defer]` findings are logged in this ledger
4. **Sprint status** — the story key in `sprint-status.yaml` is updated to `done`

If any of these disagree, do not proceed — reconcile first.

---

## Deferred from: code review of 2-1-gcs-weight-loading (2026-07-22)

- Race condition on shared `gcs_weights_dir` across concurrent startup workers — LitServe startup is single-threaded in v1; revisit if multi-process startup is introduced
- `gs://bucket/` (empty object prefix) produces blob path `/weights.pt` rejected by GCS with confusing NotFound — path convention in dev notes prevents this; add explicit validation if operators report confusion
- No retry on transient GCS errors — explicitly v1 simplicity per dev notes; add `google.api_core.retry.Retry` in a future story
- No checksum validation after GCS download — out of scope for v1; consider adding MD5/CRC32 verification in a future hardening story

## Deferred from: code review of 2-3-structured-logging (2026-07-22)

- Cross-host redirects reuse the original pinned address in `src/input_resolver.py`, causing wrong-origin responses or TLS verification failures for valid redirects.
- URL inputs are fetched serially in `src/input_resolver.py`; a large request can consume one timeout per URL and tie up a worker.
- Concurrent workers can overwrite shared GCS artifacts in `src/model_loader.py`; revisit under a confirmed multi-process startup model.

## Deferred from: code review of 3-1-dockerfile-and-container-packaging (2026-07-23)

- Container runs as root (no USER directive in Dockerfile) — NGC base image default; add non-root user when hardening for production.

## Deferred from: code review of 3-2-vertex-ai-deployment-and-authentication (2026-07-23)

- Token expiry during long load tests (>60min) — `get_access_token()` fetches once; default 60s duration is safe but longer runs may hit 401s mid-test.
- NFR validation (AC-4) requires live deployment evidence — cannot verify throughput/latency targets in code review alone.
