---
title: "Product Brief: Object Detection Inference API"
status: final
created: 2026-07-21
updated: 2026-07-21
---

# Product Brief: Object Detection Inference API

## Executive Summary

A containerized object detection inference API deployed on Vertex AI, serving SSD-MobileNetV3 via LitServe. The service accepts images (base64 or URL) and returns bounding boxes, class labels, and confidence scores. Internal teams consume it as part of a larger pipeline; a separate server handles image uploads upstream.

The immediate goal: deploy against TorchVision's pretrained COCO weights and hit 50 images/second on an L4 GPU, establishing a performance baseline. The model, output classes, and weights will evolve; the serving infrastructure is the durable investment.

## The Problem

No serving infrastructure exists today. Before investing in model training and class customization, the team must validate that the serving layer meets throughput targets and supports iteration without re-architecting.

## The Solution

A containerized PyTorch inference service built on LitServe, deployed to Vertex AI endpoints.

**Request flow:**
1. Internal caller sends an image via base64-encoded payload or a public/signed URL.
2. Service decodes or fetches the image, preprocesses it, and runs inference.
3. Service returns bounding boxes, class labels, and confidence scores as JSON.

**Key design decisions:**
- **LitServe** handles serving, dynamic batching, and request management.
- **Batch size is configurable** — callers may send single images at high concurrency or explicit batches; the system adapts.
- **Model weights load from a GCS bucket** at container startup, decoupling weight updates from container builds.
- **SSD-MobileNetV3** pretrained on COCO via TorchVision — small, fast, well-tested. Swap in custom checkpoints later by changing the GCS path.

## Success Criteria

| Metric | Target |
|--------|--------|
| Throughput | 50 images/second on a single L4 GPU |
| Deployment | Runs on Vertex AI with endpoint authentication |
| Weights | Loaded from GCS, swappable without container rebuild |
| API contract | Input/output schema stable across model swaps |

## Scope

**In for v1:**
- Containerized LitServe service with SSD-MobileNetV3 (COCO pretrained)
- Base64 and URL input support
- JSON response: bounding boxes, class labels, confidence scores
- Configurable batching
- GCS-based weight loading
- Vertex AI deployment on L4 GPU
- Vertex AI endpoint authentication

**Out for v1:**
- Custom-trained models (future — swap weights via GCS path)
- Segmentation mask output (future consideration)
- API key or additional auth layers
- Auto-scaling configuration tuning
- Model versioning / A-B testing infrastructure

## Vision

The serving layer becomes the standard internal inference endpoint. As models and classes change, only the weights and a class-name config need updating — the container, API contract, and deployment pipeline stay stable.
