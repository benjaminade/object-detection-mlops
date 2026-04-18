# =============================================================================
# Dockerfile
# Builds the Docker image for the Object Detection Flask Application
# 7147COMP Enterprise Machine Learning — Coursework 2
#
# Build command:
#   docker build -t object-detection-flask .
#
# Run command (standalone, without Docker Compose):
#   docker run -p 5000:5000 object-detection-flask
#
# Note: For full functionality, run via docker-compose.yml so the Flask
# container can communicate with the TF Serving container.
# =============================================================================

# -----------------------------------------------------------------------------
# Base image — official Python 3.10 slim variant
# Slim reduces the image size by excluding unnecessary system packages
# while retaining everything needed to run Python applications
# -----------------------------------------------------------------------------
FROM python:3.10-slim

# -----------------------------------------------------------------------------
# Set environment variables
# PYTHONDONTWRITEBYTECODE — prevents Python from writing .pyc files to disk
# PYTHONUNBUFFERED       — ensures print/log output appears in Docker logs
#                          immediately rather than being buffered
# -----------------------------------------------------------------------------
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# -----------------------------------------------------------------------------
# Set the working directory inside the container
# All subsequent commands run relative to this path
# -----------------------------------------------------------------------------
WORKDIR /app

# -----------------------------------------------------------------------------
# Install system dependencies
# libgl1 and libglib2.0-0 are required by OpenCV (if used for image processing)
# fonts-dejavu-core provides DejaVu fonts used by inference.py for
# drawing bounding box labels onto detected images
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    fonts-dejavu-core \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# Copy and install Python dependencies
# Copying requirements.txt before the rest of the code means Docker
# caches this layer — if only app code changes, dependencies are not
# reinstalled on every build (faster rebuilds during development)
# -----------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------------------------------------------------------
# Copy the entire Flask application into the container
# This includes app.py, inference.py, metrics.py, templates/, and static/
# The models/ directory is NOT copied — it is mounted as a Docker volume
# so the same model files are shared between the Flask and TF Serving containers
# -----------------------------------------------------------------------------
COPY . .

# -----------------------------------------------------------------------------
# Create the directories Flask writes to at runtime
# originals/ — stores unclassified uploaded images (brief requirement)
# static/uploads/ — stores annotated result images for browser display
# -----------------------------------------------------------------------------
RUN mkdir -p originals static/uploads

# -----------------------------------------------------------------------------
# Expose port 5000 — the default Flask development server port
# This port is mapped to the host in docker-compose.yml
# -----------------------------------------------------------------------------
EXPOSE 5000

# -----------------------------------------------------------------------------
# Start the Flask application
# host=0.0.0.0 allows connections from outside the container
# This is required for Docker port mapping to work correctly
# -----------------------------------------------------------------------------
CMD ["python", "app.py"]
