"""
metrics.py
----------
In-memory metrics store for the MLOps inference dashboard.

Tracks and aggregates inference statistics across all requests served
during the current application session. This module implements the
observability layer described in the CW1 system design, mirroring the
role that Prometheus would play in a full production deployment.

Metrics collected:
    - Inference latency (ms) per request — for trend chart
    - Number of detections per request
    - Confidence scores per detection — for histogram
    - Total request count
    - Original image filenames and timestamps — for request log

Thread safety:
    The metrics list is appended to but never mutated in place, making
    it safe for Flask's single-threaded development server. For
    multi-worker production deployments, replace with Redis or a
    proper time-series store (e.g. Prometheus with push gateway).
"""

import statistics
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------

# Each entry in _records represents one completed inference request.
# Structure: {"latency_ms": float, "num_detections": int,
#             "scores": [float], "filename": str, "timestamp": str}
_records: list[dict] = []

# Flat list of all confidence scores across all requests — used for the
# confidence distribution histogram on the metrics dashboard.
_all_scores: list[float] = []

# Cap the number of records kept in memory to avoid unbounded growth
# during a long-running session.
MAX_RECORDS = 500


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def record(
    latency_ms: float,
    num_detections: int,
    scores: list[float],
    filename: str,
) -> None:
    """
    Record the metrics from one completed inference request.

    Called by app.py immediately after a successful inference run.
    Appends a new entry to the in-memory records list and updates the
    global scores pool.

    Args:
        latency_ms:     Time taken by the TF Serving call in milliseconds.
        num_detections: Number of objects detected above confidence threshold.
        scores:         List of confidence scores for each detection.
        filename:       Original filename of the uploaded image.
    """
    global _records, _all_scores

    _records.append({
        "latency_ms":     round(latency_ms, 1),
        "num_detections": num_detections,
        "scores":         scores,
        "filename":       filename,
        "timestamp":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    # Accumulate scores into the flat pool for histogram computation.
    _all_scores.extend(scores)

    # Trim oldest records if we exceed the memory cap.
    if len(_records) > MAX_RECORDS:
        removed = _records.pop(0)
        # Remove the corresponding scores from the pool.
        for s in removed["scores"]:
            try:
                _all_scores.remove(s)
            except ValueError:
                pass


def get_summary() -> dict:
    """
    Compute and return aggregated metrics for the dashboard.

    Calculates summary statistics from all recorded requests and formats
    the data structures expected by metrics.html:

        - Scalar KPIs (total requests, average latency, etc.)
        - Latency history list for the trend chart (last 50 requests)
        - Confidence histogram buckets for the distribution chart
        - Recent request log (last 10 requests)

    Returns:
        A dictionary with the following keys:

        total_requests  int    — number of inference requests served
        avg_latency_ms  float  — mean inference latency across all requests
        min_latency_ms  float  — fastest single inference
        max_latency_ms  float  — slowest single inference
        total_detections int   — cumulative objects detected
        avg_detections  float  — mean detections per request
        latency_history list   — [{"index": int, "latency": float}, ...]
        confidence_histogram list — [{"bucket": str, "count": int}, ...]
        recent_requests list   — last 10 records (newest first)
        has_data        bool   — False when no requests have been made yet
    """
    # Return a safe empty state when no requests have been processed yet.
    if not _records:
        return {
            "has_data":             False,
            "total_requests":       0,
            "avg_latency_ms":       0.0,
            "min_latency_ms":       0.0,
            "max_latency_ms":       0.0,
            "total_detections":     0,
            "avg_detections":       0.0,
            "latency_history":      [],
            "confidence_histogram": _empty_histogram(),
            "recent_requests":      [],
        }

    latencies   = [r["latency_ms"]     for r in _records]
    det_counts  = [r["num_detections"] for r in _records]

    # Latency history — last 50 requests for the trend chart.
    # Each point carries a sequential index for the x-axis.
    history_slice = _records[-50:]
    latency_history = [
        {"index": i + 1, "latency": r["latency_ms"]}
        for i, r in enumerate(history_slice)
    ]

    # Recent request log — last 10 requests, newest first.
    recent_requests = list(reversed(_records[-10:]))

    return {
        "has_data":         True,
        "total_requests":   len(_records),
        "avg_latency_ms":   round(statistics.mean(latencies), 1),
        "min_latency_ms":   round(min(latencies), 1),
        "max_latency_ms":   round(max(latencies), 1),
        "total_detections": sum(det_counts),
        "avg_detections":   round(statistics.mean(det_counts), 1),
        "latency_history":  latency_history,
        "confidence_histogram": _build_histogram(_all_scores),
        "recent_requests":  recent_requests,
    }


def reset() -> None:
    """
    Clear all recorded metrics.

    Provided for testing purposes and could be exposed as an admin
    endpoint in a production system to reset the rolling window.
    """
    global _records, _all_scores
    _records = []
    _all_scores = []


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_histogram(scores: list[float]) -> list[dict]:
    """
    Build a confidence score frequency histogram with 10 fixed buckets.

    Buckets span 0.0–1.0 in increments of 0.1, labelled as percentage
    ranges (e.g. "50–60%") for display on the metrics dashboard.

    Args:
        scores: Flat list of all confidence scores.

    Returns:
        List of {"bucket": str, "count": int} dicts, one per bucket.
    """
    # Define 10 equal-width buckets from 0% to 100%.
    buckets = [
        {"bucket": f"{i * 10}–{(i + 1) * 10}%", "count": 0}
        for i in range(10)
    ]

    for score in scores:
        # Map score [0.0, 1.0] to bucket index [0, 9].
        # Clamp to 9 to handle a score of exactly 1.0.
        bucket_index = min(int(score * 10), 9)
        buckets[bucket_index]["count"] += 1

    return buckets


def _empty_histogram() -> list[dict]:
    """
    Return a zeroed histogram for the empty-state dashboard display.

    Returns:
        List of {"bucket": str, "count": 0} dicts.
    """
    return [
        {"bucket": f"{i * 10}–{(i + 1) * 10}%", "count": 0}
        for i in range(10)
    ]
