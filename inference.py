"""
inference.py
------------
Handles all communication with the TensorFlow Serving REST API and
all image pre/post-processing for the object detection pipeline.

Responsibilities:
    1. Preprocess uploaded images into the tensor format expected by TF Serving
    2. Send the inference request to TF Serving via HTTP REST (port 8501)
    3. Parse the detection response (boxes, class IDs, scores)
    4. Draw bounding boxes and class labels onto the image
    5. Return the annotated image and structured detection data to app.py

Model: Faster R-CNN ResNet-50 FPN (TF2 Model Zoo)
Protocol: REST  — POST to /v1/models/faster_rcnn:predict
"""

import io
import time
import json
import base64
import logging
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

# URL of the TF Serving REST prediction endpoint.
# "tf-serving" resolves to the TF Serving container via Docker's internal DNS
# when running under Docker Compose. Use "localhost" for local (non-Docker) runs.
TF_SERVING_URL = "http://tf-serving:8501/v1/models/faster_rcnn:predict"

# Confidence threshold — detections below this score are discarded.
# 0.5 is a sensible default for Faster R-CNN; lower it to see more detections.
CONFIDENCE_THRESHOLD = 0.5

# Maximum image dimension before resizing. Faster R-CNN accepts variable sizes
# but very large images slow inference and use excessive memory.
MAX_IMAGE_DIMENSION = 1024

# Bounding box visual settings
BOX_COLOUR = "#00FF88"        # Bright green — clearly visible on most images
TEXT_BG_COLOUR = "#00FF88"    # Matching background behind class label text
TEXT_COLOUR = "#000000"       # Black text on green background for contrast
BOX_LINE_WIDTH = 3            # Pixel width of the bounding box border

# COCO 2017 class labels — index 0 is background (unused).
# Faster R-CNN from the TF2 Model Zoo is trained on COCO 90-class variant.
COCO_LABELS = {
    1: "person",        2: "bicycle",      3: "car",
    4: "motorcycle",    5: "airplane",     6: "bus",
    7: "train",         8: "truck",        9: "boat",
    10: "traffic light",11: "fire hydrant",13: "stop sign",
    14: "parking meter",15: "bench",       16: "bird",
    17: "cat",          18: "dog",         19: "horse",
    20: "sheep",        21: "cow",         22: "elephant",
    23: "bear",         24: "zebra",       25: "giraffe",
    27: "backpack",     28: "umbrella",    31: "handbag",
    32: "tie",          33: "suitcase",    34: "frisbee",
    35: "skis",         36: "snowboard",   37: "sports ball",
    38: "kite",         39: "baseball bat",40: "baseball glove",
    41: "skateboard",   42: "surfboard",   43: "tennis racket",
    44: "bottle",       46: "wine glass",  47: "cup",
    48: "fork",         49: "knife",       50: "spoon",
    51: "bowl",         52: "banana",      53: "apple",
    54: "sandwich",     55: "orange",      56: "broccoli",
    57: "carrot",       58: "hot dog",     59: "pizza",
    60: "donut",        61: "cake",        62: "chair",
    63: "couch",        64: "potted plant",65: "bed",
    67: "dining table", 70: "toilet",      72: "tv",
    73: "laptop",       74: "mouse",       75: "remote",
    76: "keyboard",     77: "cell phone",  78: "microwave",
    79: "oven",         80: "toaster",     81: "sink",
    82: "refrigerator", 84: "book",        85: "clock",
    86: "vase",         87: "scissors",    88: "teddy bear",
    89: "hair drier",   90: "toothbrush",
}


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(image_bytes: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Convert raw image bytes into a numpy array ready for TF Serving.

    Faster R-CNN expects a uint8 RGB tensor of shape [1, H, W, 3].
    The image is resized if either dimension exceeds MAX_IMAGE_DIMENSION
    to keep inference time reasonable while preserving aspect ratio.

    Args:
        image_bytes: Raw bytes of the uploaded image file.

    Returns:
        A tuple of:
            - numpy array of shape [1, H, W, 3], dtype uint8
            - (original_width, original_height) for bounding box rescaling
    """
    # Open image from bytes using Pillow and convert to RGB.
    # RGBA and palette images are converted so TF Serving always receives
    # a standard 3-channel tensor.
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_size = image.size  # (width, height)

    # Resize if the image is larger than MAX_IMAGE_DIMENSION on either axis.
    # thumbnail() preserves aspect ratio and modifies in place.
    if max(image.size) > MAX_IMAGE_DIMENSION:
        image.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.LANCZOS)
        logger.info(
            "Image resized from %s to %s for inference", original_size, image.size
        )

    # Convert to numpy uint8 array and add the batch dimension.
    # Shape becomes [1, H, W, 3] as required by TF Serving.
    image_array = np.array(image, dtype=np.uint8)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array, original_size


# ---------------------------------------------------------------------------
# TF Serving REST call
# ---------------------------------------------------------------------------

def call_tf_serving(image_array: np.ndarray) -> dict:
    """
    Send a preprocessed image tensor to TF Serving and return the raw
    prediction response as a Python dictionary.

    The REST API expects a JSON body with the tensor encoded as a nested
    list under the key "instances". TF Serving returns a JSON object
    containing "predictions" — a list with one entry per batch item.

    Args:
        image_array: Numpy array of shape [1, H, W, 3], dtype uint8.

    Returns:
        The parsed JSON response from TF Serving as a dictionary.

    Raises:
        RuntimeError: If TF Serving returns a non-200 status code or
                      the request times out.
    """
    # Serialise the numpy array to a nested Python list.
    # TF Serving's REST API accepts JSON — it cannot receive raw binary.
    payload = json.dumps({"instances": image_array.tolist()})

    logger.info("Sending inference request to TF Serving: %s", TF_SERVING_URL)

    try:
        response = requests.post(
            TF_SERVING_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            timeout=30,  # 30-second timeout — GPU inference is typically <1s
        )
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to TF Serving. "
            "Ensure the tf-serving container is running."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "TF Serving request timed out after 30 seconds."
        ) from exc

    # Raise an exception for any non-200 HTTP status code.
    if response.status_code != 200:
        raise RuntimeError(
            f"TF Serving returned HTTP {response.status_code}: {response.text}"
        )

    return response.json()


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def parse_detections(
    tf_response: dict,
    image_width: int,
    image_height: int,
) -> list[dict]:
    """
    Extract and filter detection results from the TF Serving response.

    Faster R-CNN returns bounding boxes as normalised coordinates in the
    range [0, 1] relative to the image dimensions. This function converts
    them to absolute pixel coordinates and discards low-confidence detections.

    TF Serving response structure for Faster R-CNN:
        predictions[0]:
            detection_boxes:   [[ymin, xmin, ymax, xmax], ...]  (normalised)
            detection_classes: [class_id, ...]                  (float)
            detection_scores:  [score, ...]                     (float 0-1)
            num_detections:    total detections before filtering (float)

    Args:
        tf_response:  Raw JSON response dict from call_tf_serving().
        image_width:  Width of the image (pixels) — used to scale boxes.
        image_height: Height of the image (pixels) — used to scale boxes.

    Returns:
        A list of detection dictionaries, each containing:
            {
                "label":      str   — human-readable class name,
                "score":      float — confidence score (0.0 – 1.0),
                "box":        [x0, y0, x1, y1] in absolute pixels,
                "score_pct":  str   — score formatted as "72.4%"
            }
        Sorted by confidence score, highest first.
        Only detections above CONFIDENCE_THRESHOLD are included.
    """
    # TF Serving wraps results in a "predictions" list (one entry per batch).
    prediction = tf_response["predictions"][0]

    boxes   = prediction["detection_boxes"]    # normalised [ymin, xmin, ymax, xmax]
    classes = prediction["detection_classes"]  # float class IDs
    scores  = prediction["detection_scores"]   # confidence scores
    num     = int(prediction["num_detections"])

    detections = []

    for i in range(num):
        score = float(scores[i])

        # Skip detections below the confidence threshold.
        if score < CONFIDENCE_THRESHOLD:
            continue

        # Convert normalised coordinates to absolute pixel values.
        # TF Serving uses [ymin, xmin, ymax, xmax] order.
        ymin, xmin, ymax, xmax = boxes[i]
        x0 = int(xmin * image_width)
        y0 = int(ymin * image_height)
        x1 = int(xmax * image_width)
        y1 = int(ymax * image_height)

        # Look up the human-readable label; fall back to the numeric ID.
        class_id = int(classes[i])
        label = COCO_LABELS.get(class_id, f"class_{class_id}")

        detections.append({
            "label":     label,
            "score":     round(score, 4),
            "score_pct": f"{score * 100:.1f}%",
            "box":       [x0, y0, x1, y1],
        })

    # Return sorted by confidence — highest first.
    detections.sort(key=lambda d: d["score"], reverse=True)

    logger.info("Parsed %d detections above threshold %.2f", len(detections), CONFIDENCE_THRESHOLD)
    return detections


# ---------------------------------------------------------------------------
# Bounding box annotation
# ---------------------------------------------------------------------------

def annotate_image(image_bytes: bytes, detections: list[dict]) -> bytes:
    """
    Draw bounding boxes and class labels onto the image.

    Each detection gets a coloured rectangle and a label tag showing the
    class name and confidence percentage. The annotated image is returned
    as JPEG bytes for storage and display.

    Args:
        image_bytes: Raw bytes of the original uploaded image.
        detections:  List of detection dicts from parse_detections().

    Returns:
        JPEG bytes of the annotated image.
    """
    # Re-open the original image at its natural resolution for annotation.
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Attempt to load a TrueType font for labels; fall back to the PIL default.
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except IOError:
        font = ImageFont.load_default()

    for det in detections:
        x0, y0, x1, y1 = det["box"]
        label_text = f"{det['label']}  {det['score_pct']}"

        # Draw the bounding box rectangle.
        draw.rectangle([x0, y0, x1, y1], outline=BOX_COLOUR, width=BOX_LINE_WIDTH)

        # Measure the label text to size the background rectangle.
        bbox = draw.textbbox((x0, y0), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        # Draw the label background rectangle directly above the bounding box.
        # If the box is near the top of the image, place the label inside instead.
        label_y = y0 - text_h - 4 if y0 > text_h + 4 else y0 + 4
        draw.rectangle(
            [x0, label_y, x0 + text_w + 6, label_y + text_h + 4],
            fill=TEXT_BG_COLOUR,
        )

        # Draw the label text on top of its background.
        draw.text((x0 + 3, label_y + 2), label_text, fill=TEXT_COLOUR, font=font)

    # Encode the annotated image to JPEG bytes.
    output_buffer = io.BytesIO()
    image.save(output_buffer, format="JPEG", quality=92)
    return output_buffer.getvalue()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_inference(image_bytes: bytes) -> dict:
    """
    Full inference pipeline — the single function called by app.py.

    Orchestrates preprocessing, the TF Serving call, response parsing,
    and image annotation. Also records inference latency for the metrics
    dashboard.

    Args:
        image_bytes: Raw bytes of the uploaded image file.

    Returns:
        A dictionary containing:
            {
                "detections":      list[dict]  — parsed detection results,
                "annotated_image": bytes       — JPEG bytes of annotated image,
                "latency_ms":      float       — inference time in milliseconds,
                "image_width":     int         — width of the processed image,
                "image_height":    int         — height of the processed image,
            }

    Raises:
        RuntimeError: Propagated from call_tf_serving() on connection failure.
    """
    # --- Step 1: Preprocess ---
    image_array, (orig_w, orig_h) = preprocess_image(image_bytes)

    # Derive the actual dimensions used for inference (may differ after resize).
    inf_h, inf_w = image_array.shape[1], image_array.shape[2]

    # --- Step 2: Call TF Serving and measure latency ---
    start_time = time.time()
    tf_response = call_tf_serving(image_array)
    latency_ms = (time.time() - start_time) * 1000

    logger.info("TF Serving inference completed in %.1f ms", latency_ms)

    # --- Step 3: Parse detections ---
    # Use original image dimensions for box coordinate scaling.
    # Annotation is drawn on the original image so coordinates must
    # match the original resolution, not the resized inference size.
    detections = parse_detections(tf_response, orig_w, orig_h)

    # --- Step 4: Annotate the original image ---
    # Annotate at full original resolution for best visual quality.
    annotated_image = annotate_image(image_bytes, detections)

    return {
        "detections":      detections,
        "annotated_image": annotated_image,
        "latency_ms":      round(latency_ms, 1),
        "image_width":     orig_w,
        "image_height":    orig_h,
    }
