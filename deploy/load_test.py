#!/usr/bin/env python3
"""Load test for bmad-serve Vertex AI endpoint.

Validates NFR-1 (50 images/second throughput) and NFR-2 (p99 latency < 5s)
by sending concurrent requests to the deployed endpoint.

Usage:
    python deploy/load_test.py \
        --endpoint-id ENDPOINT_ID \
        --project clgx-imanalytics-app-sbx-7342 \
        --region us-central1 \
        --rps 50 \
        --duration 60

Prerequisites:
    - pip install aiohttp google-auth
    - gcloud auth application-default login (or service account credentials)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

try:
    import aiohttp
    import google.auth
    import google.auth.transport.requests
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install aiohttp google-auth")
    sys.exit(1)


# Minimal 1x1 red PNG for load testing (avoids client-side image bottleneck)
TINY_PNG_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00"
    b"\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00"
    b"\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")


def get_access_token() -> str:
    """Get a valid access token using application default credentials."""
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    credentials.refresh(google.auth.transport.requests.Request())
    return credentials.token


def build_predict_url(project: str, region: str, endpoint_id: str) -> str:
    """Build the Vertex AI predict endpoint URL."""
    # endpoint_id can be just the numeric ID or full resource name
    if "/" in endpoint_id:
        resource_name = endpoint_id
    else:
        resource_name = f"projects/{project}/locations/{region}/endpoints/{endpoint_id}"
    return f"https://{region}-aiplatform.googleapis.com/v1/{resource_name}:predict"


def build_payload() -> str:
    """Build a JSON payload with a pre-encoded test image."""
    return json.dumps({"instances": [{"images": [TINY_PNG_B64]}]})


async def send_request(
    session: aiohttp.ClientSession,
    url: str,
    payload: str,
    headers: dict[str, str],
    results: list[dict],
) -> None:
    """Send a single prediction request and record timing."""
    start = time.perf_counter()
    try:
        async with session.post(url, data=payload, headers=headers) as resp:
            elapsed = time.perf_counter() - start
            status = resp.status
            results.append({"status": status, "latency": elapsed})
    except Exception as e:
        elapsed = time.perf_counter() - start
        results.append({"status": -1, "latency": elapsed, "error": str(e)})


async def run_load_test(
    url: str,
    token: str,
    rps: int,
    duration: int,
) -> list[dict]:
    """Run the load test at the specified RPS for the given duration."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = build_payload()
    results: list[dict] = []
    if rps <= 0:
        raise ValueError(f"rps must be > 0, got: {rps}")
    interval = 1.0 / rps

    connector = aiohttp.TCPConnector(limit=rps * 2)
    timeout = aiohttp.ClientTimeout(total=30)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        start_time = time.perf_counter()
        tasks: list[asyncio.Task] = []

        while (time.perf_counter() - start_time) < duration:
            task = asyncio.create_task(
                send_request(session, url, payload, headers, results)
            )
            tasks.append(task)
            await asyncio.sleep(interval)

        # Wait for all in-flight requests to complete
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    return results


def analyze_results(results: list[dict], rps: int, duration: int) -> dict:
    """Analyze load test results and check NFR compliance."""
    total = len(results)
    successful = [r for r in results if r["status"] == 200]
    failed = [r for r in results if r["status"] != 200]
    latencies = [r["latency"] for r in successful]

    if not latencies:
        return {
            "total_requests": total,
            "successful": 0,
            "failed": total,
            "throughput_rps": 0.0,
            "p50_latency": 0.0,
            "p95_latency": 0.0,
            "p99_latency": 0.0,
            "nfr1_met": False,
            "nfr2_met": False,
            "errors": [r.get("error", f"HTTP {r['status']}") for r in failed[:10]],
        }

    latencies_sorted = sorted(latencies)
    p50 = latencies_sorted[int(len(latencies_sorted) * 0.50)]
    p95 = latencies_sorted[int(len(latencies_sorted) * 0.95)]
    p99 = latencies_sorted[int(len(latencies_sorted) * 0.99)]
    throughput = len(successful) / duration

    nfr1_met = throughput >= rps  # NFR-1: sustain target RPS
    nfr2_met = p99 < 5.0  # NFR-2: p99 < 5 seconds

    return {
        "total_requests": total,
        "successful": len(successful),
        "failed": len(failed),
        "throughput_rps": round(throughput, 2),
        "target_rps": rps,
        "p50_latency": round(p50, 3),
        "p95_latency": round(p95, 3),
        "p99_latency": round(p99, 3),
        "nfr1_met": nfr1_met,
        "nfr2_met": nfr2_met,
        "nfr1_detail": f"Throughput {throughput:.1f} img/s vs target {rps} img/s",
        "nfr2_detail": f"p99 latency {p99:.3f}s vs target 5.0s",
        "errors": [r.get("error", f"HTTP {r['status']}") for r in failed[:5]],
    }


def print_report(report: dict) -> None:
    """Print a formatted load test report."""
    print("\n" + "=" * 60)
    print("  bmad-serve Load Test Report")
    print("=" * 60)
    print(f"\n  Total Requests:    {report['total_requests']}")
    print(f"  Successful:        {report['successful']}")
    print(f"  Failed:            {report['failed']}")
    print(f"\n  Throughput:        {report['throughput_rps']} img/s (target: {report.get('target_rps', 'N/A')})")
    print(f"  p50 Latency:       {report['p50_latency']}s")
    print(f"  p95 Latency:       {report['p95_latency']}s")
    print(f"  p99 Latency:       {report['p99_latency']}s")
    print(f"\n  NFR-1 (throughput): {'PASS' if report['nfr1_met'] else 'FAIL'} — {report.get('nfr1_detail', '')}")
    print(f"  NFR-2 (p99 < 5s):   {'PASS' if report['nfr2_met'] else 'FAIL'} — {report.get('nfr2_detail', '')}")

    if report["errors"]:
        print(f"\n  Sample Errors ({len(report['errors'])} shown):")
        for err in report["errors"]:
            print(f"    - {err}")

    print("\n" + "=" * 60)

    if not report["nfr1_met"] or not report["nfr2_met"]:
        print("\n  Recommended Tuning:")
        if not report["nfr1_met"]:
            print("    - Increase max-replica-count for horizontal scaling")
            print("    - Consider larger machine type or multiple GPUs")
            print("    - Profile model inference for optimization opportunities")
        if not report["nfr2_met"]:
            print("    - Check if model warm-up is needed (cold start)")
            print("    - Reduce image preprocessing overhead")
            print("    - Consider request batching at the service level")
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load test bmad-serve Vertex AI endpoint"
    )
    parser.add_argument(
        "--endpoint-id",
        required=True,
        help="Vertex AI endpoint ID (numeric or full resource name)",
    )
    parser.add_argument(
        "--project",
        required=True,
        help="GCP project ID",
    )
    parser.add_argument(
        "--region",
        default="us-central1",
        help="GCP region (default: us-central1)",
    )
    parser.add_argument(
        "--rps",
        type=int,
        default=50,
        help="Target requests per second (default: 50)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        help="Test duration in seconds (default: 60)",
    )
    parser.add_argument(
        "--output",
        help="Optional path to write JSON results",
    )
    return parser.parse_args()


async def main() -> int:
    args = parse_args()

    print(f"Preparing load test: {args.rps} RPS for {args.duration}s")
    print(f"Endpoint: {args.endpoint_id}")
    print(f"Project: {args.project}, Region: {args.region}")

    # Get auth token
    print("Obtaining access token...")
    token = get_access_token()

    # Build URL
    url = build_predict_url(args.project, args.region, args.endpoint_id)
    print(f"Target URL: {url}")

    # Run load test
    print(f"\nStarting load test ({args.rps} img/s for {args.duration}s)...")
    results = await run_load_test(url, token, args.rps, args.duration)

    # Analyze and report
    report = analyze_results(results, args.rps, args.duration)
    print_report(report)

    # Optionally write JSON output
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(f"\nResults written to: {args.output}")

    # Exit code: 0 if both NFRs met, 1 otherwise
    return 0 if (report["nfr1_met"] and report["nfr2_met"]) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
