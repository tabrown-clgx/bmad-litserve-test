# Rubric Walker Review — Architecture Spine

**Spine:** `ARCHITECTURE-SPINE.md` (Object Detection Inference API)
**PRD:** `prd.md` (Object Detection Inference API)
**Reviewer:** Rubric Walker
**Date:** 2026-07-21

---

## Verdict: CONDITIONAL PASS

---

## Findings

### F1 — Stack versions unverifiable and likely stale (Checklist #4)

**Severity: MEDIUM**

PyTorch `2.13.0`, TorchVision `0.28.0`, and LitServe `0.2.17` cannot be verified as current releases. As of the review date these version numbers appear projected or fictional — PyTorch was at ~2.6 in early 2026, and LitServe was pre-1.0. If these are pinned to actual internal builds, that should be annotated. If they are aspirational, the spine is building on an unvalidated stack. The NVIDIA base image tag is also unspecified (just "matching CUDA for L4") — this must be a concrete tag before any Dockerfile is written.

**Action:** Pin every version to an actually-published release and record the base image tag verbatim.

### F2 — Operations dimension is silent (Checklist #6)

**Severity: HIGH**

The spine says nothing about: CI/CD pipeline (how the container gets built, pushed to Artifact Registry, deployed to Vertex AI), rollback procedure, secrets/service-account provisioning, or the Vertex AI endpoint resource configuration (machine type, min replicas, traffic split, health check grace period). These are not deferred — they are simply absent. Two developers could make incompatible deployment choices (e.g., Cloud Build vs. GitHub Actions, or different service accounts with different GCS permissions) without violating any AD.

**Action:** Add an AD or at minimum a Consistency Convention row that fixes: container registry path, CI/CD tool, deployment method (gcloud CLI / Terraform / console), and the service account identity used for GCS access.

### F3 — GCP region value is wrong (Checklist #4)

**Severity: LOW**

The spine lists region `us-central-1`. The correct GCP region identifier is `us-central1` (no hyphen before the digit). This will cause deployment failures if used literally.

**Action:** Correct to `us-central1`.

### F4 — AD-6 logging module name shadows stdlib (Checklist #3)

**Severity: LOW**

The structural seed names the module `logging.py`. This shadows Python's stdlib `logging` module, which will cause import errors or silent misbehavior in any module that does `import logging`. The AD itself is sound, but the naming creates a predictable divergence point — one developer will rename it ad-hoc, another won't.

**Action:** Rename to `log.py`, `logger.py`, or `structured_logging.py` in both the structural seed and AD-6.

### F5 — Privacy constraint on URL logging contradicts itself vs. spine silence (Checklist #6)

**Severity: LOW**

The PRD states signed URLs (which contain credentials in query params) are "logged as-is for debuggability." The spine's logging convention does not address this, nor does any AD. This is a security-sensitive decision that should be explicitly decided or deferred with a noted risk — not silent.

**Action:** Add a convention row or AD note stating whether URLs (including signed URL tokens) appear in logs, and the accepted risk.

---

## Checklist Summary

| # | Question | Result |
|---|----------|--------|
| 1 | Fixes real divergence points, misses none? | Mostly yes — operations/deployment is the gap (F2) |
| 2 | Every AD rule enforceable and prevents its divergence? | Yes — rules are concrete and testable |
| 3 | Deferred items let units diverge? | No — deferred items are correctly scoped |
| 4 | Named tech verified-current? | No — versions unverifiable (F1), region typo (F3) |
| 5 | Covers PRD capabilities? | Yes — all 15 FRs mapped |
| 6 | Every dimension decided/deferred/open? | No — operations/CI/CD silent (F2), URL logging policy silent (F5) |
