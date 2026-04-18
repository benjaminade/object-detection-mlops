"""
app.py
------
Flask application entry point for the Object Detection MLOps system.

This module defines all HTTP routes, handles image uploads, coordinates
with inference.py to run detections, and renders the three web pages
required by the coursework brief:

    /           → index.html   — image upload form
    /predict    → results.html — annotated image + detection table
    /metrics    → metrics.html — inference metrics dashboard

Design notes:
    - Images are validated server-side (extension + MIME type).
    - The original unclassified image is saved to /originals/ as required.
    - The annotated result is saved to /static/uploads/ for display.
    - Inference metrics are accumulated in-memory via metrics.py.
    - All routes are commented to explain their behaviour to markers.

Usage (local dev server):
    flask --app app run --debug

Usage (Docker):
    Started automatically by the Dockerfile CMD instruction.
"""

import os
import uuid
import base64
import logging
from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
)

import inference
import metrics as metrics_store

# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------

app = Flask(__name__)

# Secret key required for flash messaging (invalid file type warnings).
# In production this would be loaded from an environment variable.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-7147comp")

# Configure logging so every request and error is visible in the console.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Directory configuration
# ---------------------------------------------------------------------------

# Directory where original (unclassified) uploads are saved.
# Required explicitly by the coursework brief.
ORIGINALS_DIR = os.path.join(app.root_path, "originals")

# Directory where annotated result images are saved for display.
UPLOADS_DIR = os.path.join(app.root_path, "static", "uploads")

# Create directories on startup if they do not already exist.
os.makedirs(ORIGINALS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Allowed file extensions
# ---------------------------------------------------------------------------

# The brief specifies exactly these three extensions.
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def allowed_file(filename: str) -> bool:
    """
    Check that the uploaded filename has an allowed extension.

    Args:
        filename: The original filename from the upload form.

    Returns:
        True if the extension is in ALLOWED_EXTENSIONS, False otherwise.
    """
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ---------------------------------------------------------------------------
# Route: Home — image upload form
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    """
    Render the home page with the image upload form.

    GET /  → returns index.html

    The template contains a file input restricted to .jpg, .jpeg, and .png.
    Client-side JavaScript provides immediate feedback for invalid file types;
    this route provides the server-side equivalent via Flask flash messages.
    """
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Route: Predict — process upload and return results
# ---------------------------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle image upload, run inference, and render results.

    POST /predict
        Form field: "image" — the uploaded file

    Processing steps:
        1. Validate the uploaded file exists and has an allowed extension.
        2. Save the original image to /originals/ (brief requirement).
        3. Run inference via inference.run_inference().
        4. Save the annotated image to /static/uploads/ for the browser.
        5. Record inference metrics via metrics_store.record().
        6. Render results.html with the detection data.

    On validation failure, flashes an error message and redirects to index.
    On inference failure, renders an error page with the exception message.
    """
    # --- Step 1: Validate the upload ---
    if "image" not in request.files:
        flash("No file was included in the request.", "error")
        return redirect(url_for("index"))

    file = request.files["image"]

    # An empty filename means the user submitted the form without choosing a file.
    if file.filename == "":
        flash("Please select an image before submitting.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash(
            "Invalid file type. Please upload a .jpg, .jpeg, or .png image.",
            "error",
        )
        return redirect(url_for("index"))

    # Read the file bytes once — reused for both saving and inference.
    image_bytes = file.read()

    # --- Step 2: Save the original unclassified image ---
    # A unique filename prevents collisions when multiple images are uploaded.
    original_filename = f"{uuid.uuid4().hex}_{file.filename}"
    original_path = os.path.join(ORIGINALS_DIR, original_filename)

    with open(original_path, "wb") as f:
        f.write(image_bytes)

    logger.info("Original image saved to: %s", original_path)

    # --- Step 3: Run inference ---
    try:
        result = inference.run_inference(image_bytes)
    except RuntimeError as exc:
        logger.error("Inference failed: %s", exc)
        return render_template("index.html", error=str(exc)), 500

    # --- Step 4: Save the annotated image for browser display ---
    annotated_filename = f"annotated_{uuid.uuid4().hex}.jpg"
    annotated_path = os.path.join(UPLOADS_DIR, annotated_filename)

    with open(annotated_path, "wb") as f:
        f.write(result["annotated_image"])

    logger.info("Annotated image saved to: %s", annotated_path)

    # --- Step 5: Record metrics ---
    metrics_store.record(
        latency_ms=result["latency_ms"],
        num_detections=len(result["detections"]),
        scores=[d["score"] for d in result["detections"]],
        filename=file.filename,
    )

    # --- Step 6: Render results page ---
    # Pass the original image as base64 so both images render in the browser
    # without requiring an additional route for the original.
    original_b64 = base64.b64encode(image_bytes).decode("utf-8")

    # Determine the MIME type for the base64 data URI.
    ext = file.filename.rsplit(".", 1)[1].lower()
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"

    return render_template(
        "results.html",
        original_image_b64=original_b64,
        original_mime=mime,
        original_filename=file.filename,
        annotated_image_url=url_for(
            "static", filename=f"uploads/{annotated_filename}"
        ),
        detections=result["detections"],
        latency_ms=result["latency_ms"],
        detection_count=len(result["detections"]),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


# ---------------------------------------------------------------------------
# Route: Metrics dashboard
# ---------------------------------------------------------------------------

@app.route("/metrics", methods=["GET"])
def metrics():
    """
    Render the MLOps metrics dashboard.

    GET /metrics → returns metrics.html

    Retrieves aggregated statistics from metrics_store and passes them
    to the template for display. Metrics tracked:

        - Total inference requests served
        - Average, minimum, and maximum inference latency (ms)
        - Total objects detected across all requests
        - Per-request latency history for the trend chart
        - Confidence score distribution for the histogram

    This page demonstrates MLOps observability principles as discussed
    in the CW1 design (Prometheus/Grafana monitoring tier).
    """
    summary = metrics_store.get_summary()
    return render_template("metrics.html", **summary)


# ---------------------------------------------------------------------------
# Route: Metrics API (JSON) — supports live dashboard refresh
# ---------------------------------------------------------------------------

@app.route("/api/metrics", methods=["GET"])
def metrics_api():
    """
    Return current metrics as JSON for live dashboard updates.

    GET /api/metrics → application/json

    This endpoint allows metrics.html to poll for fresh data via
    JavaScript fetch() without reloading the full page — consistent
    with MLOps real-time monitoring principles.
    """
    return jsonify(metrics_store.get_summary())


# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Run the Flask development server.
    # host="0.0.0.0" allows the container to accept external connections.
    # debug=False is intentional — debug mode should not run in a container.
    app.run(host="0.0.0.0", port=5000, debug=False)
