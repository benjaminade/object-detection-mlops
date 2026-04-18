# Object Detection MLOps Application
### 7147COMP Enterprise Machine Learning — Coursework 2

A Flask-based object detection web application powered by a Faster R-CNN
ResNet-50 FPN model served through TensorFlow Serving. The system is fully
containerised using Docker Compose and demonstrates core MLOps principles
including model serving, inference monitoring, and containerised deployment.

---

## System Requirements

- Docker Desktop (v24 or above)
- NVIDIA GPU with NVIDIA Container Toolkit (for GPU inference)
- Alternatively: CPU-only mode (see note below)
- 4GB free disk space minimum

---

## Project Structure

```
object-detection-app/
├── app.py                  # Flask application — routes and upload handling
├── inference.py            # TF Serving REST client and image annotation
├── metrics.py              # In-memory MLOps metrics store
├── requirements.txt        # Python dependencies
├── Dockerfile              # Flask application container definition
├── docker-compose.yml      # Multi-container orchestration
├── models/
│   └── faster_rcnn/
│       └── 1/
│           ├── saved_model.pb
│           ├── pipeline.config
│           └── variables/
├── originals/              # Unclassified uploaded images (auto-created)
├── static/
│   ├── css/style.css       # External stylesheet
│   └── uploads/            # Annotated result images (auto-created)
└── templates/
    ├── index.html          # Upload form
    ├── results.html        # Detection results
    └── metrics.html        # MLOps metrics dashboard
```

---

## Setup and Run Instructions

### Step 1 — Ensure model files are in place

Before running the application, confirm the following files exist:

```
models/faster_rcnn/1/saved_model.pb
models/faster_rcnn/1/pipeline.config
models/faster_rcnn/1/variables/
```

These files are included in the submission zip. If they are missing,
download the Faster R-CNN ResNet-50 model from the TensorFlow 2 Model Zoo:

```
http://download.tensorflow.org/models/object_detection/tf2/20200711/faster_rcnn_resnet50_v1_640x640_coco17_tpu-8.tar.gz
```

Extract and copy the `saved_model/` contents into `models/faster_rcnn/1/`.

### Step 2 — Ensure Docker Desktop is running

Open Docker Desktop and wait until the status shows **Engine running**
before proceeding.

### Step 3 — Start both containers with Docker Compose

Open a terminal in the project root directory and run:

```bash
docker compose up --build
```

The `--build` flag rebuilds the Flask image. On subsequent runs you can
omit it:

```bash
docker compose up
```

Docker Compose will automatically:
1. Build the Flask application image from the Dockerfile
2. Pull the `tensorflow/serving:latest-gpu` image (first run only)
3. Start the TF Serving container and load the Faster R-CNN model
4. Wait for TF Serving to pass its health check before starting Flask
5. Start the Flask container once TF Serving is confirmed ready

Wait until you see both of these lines in the terminal output:

```
Container tf-serving Healthy
Running on http://0.0.0.0:5000
```

This confirms both containers are running and ready.

### Step 4 — Access the application

Open **Google Chrome** (current version recommended) and navigate to:

```
http://localhost:5000
```

**Important:** The application is designed and tested specifically for
the current version of Google Chrome. Using other browsers such as
Firefox, Safari, or Edge may result in minor styling differences.
All HTML, CSS, and JavaScript used in this application are fully
compatible with current Chrome web standards.

---

## Using the Application

### Upload page — http://localhost:5000

This is the home page where object detection begins.

1. Click the upload zone labelled **"Click to choose an image"** to open
   the file picker, or drag and drop an image directly onto the zone
2. Select a `.jpg`, `.jpeg`, or `.png` image from your computer
3. The selected filename appears inside the upload zone confirming
   your choice
4. Click **Run Detection** to submit the image for inference
5. A loading spinner appears while the image is being processed —
   do not refresh the page during this time
6. If you select an unsupported file type such as `.gif` or `.pdf`,
   an error message appears immediately and submission is blocked

**Important note on first inference latency:**
The very first detection after starting the containers will take
noticeably longer than subsequent requests — typically 5 to 10 seconds.
This is expected behaviour caused by TensorFlow Serving warming up the
Faster R-CNN model graph on first use. During warm-up, TF Serving
allocates GPU memory and JIT-compiles the computation graph. From the
second request onward, inference time drops significantly to under
1000ms. This warm-up effect is clearly visible on the Metrics dashboard
latency trend chart as a high spike on request 1 followed by a sharp
drop on subsequent requests.

### Results page — shown automatically after upload

After submission the results page displays:

- **Summary statistics** — number of objects detected, inference latency
  in milliseconds, model name, and communication protocol used
- **Original image** — the unmodified uploaded image displayed on the left
- **Annotated image** — the same image with green bounding boxes drawn
  precisely around every detected object on the right
- **Detection table** — a full table listing the image filename, each
  detected object class as a labelled badge, its confidence score shown
  as both a percentage and a visual progress bar, and the bounding box
  pixel coordinates in [x0, y0, x1, y1] format

From the results page you can click **Detect another image** to return
to the upload form, or **View metrics dashboard** to see inference
statistics accumulated across all requests.

### Metrics dashboard — http://localhost:5000/metrics

The metrics page provides real-time MLOps observability across all
inference requests made during the current session:

- **KPI cards** — total requests served, average, minimum, and maximum
  inference latency in milliseconds, total objects detected, and average
  detections per request
- **Inference latency trend** — a line chart showing latency for each
  request over time. The first request will always show a high spike
  due to model warm-up; subsequent requests stabilise at a much lower
  value demonstrating the benefit of a persistent serving container
- **Confidence score distribution** — a histogram showing how detection
  confidence scores are distributed across all detections, grouped into
  10% buckets from 0 to 100%
- **Recent requests log** — a table of the last 10 inference requests
  showing timestamp, filename, number of detections, and latency

The dashboard auto-refreshes every 10 seconds to show the latest data
without requiring a manual page reload. A JSON version of all metrics
is also available at:

```
http://localhost:5000/api/metrics
```

---

## CPU-Only Mode (No GPU)

If your machine does not have an NVIDIA GPU, edit `docker-compose.yml`:

1. Change the TF Serving image from:
   ```yaml
   image: tensorflow/serving:latest-gpu
   ```
   to:
   ```yaml
   image: tensorflow/serving
   ```

2. Remove the entire `deploy` block under the `tf-serving` service.

Then run `docker compose up --build` as normal. Inference will be slower
on CPU but fully functional.

---

## Stopping the Application

```bash
docker compose down
```

This stops and removes both containers. Your model files and uploaded
images are preserved on the host machine.

---

## Running TF Serving Manually (without Docker Compose)

To run and verify TF Serving independently:

On Mac/Linux:
```bash
docker run --rm -p 8501:8501 \
  --mount type=bind,source=$(pwd)/models/faster_rcnn,target=/models/faster_rcnn \
  -e MODEL_NAME=faster_rcnn \
  tensorflow/serving
```

On Windows PowerShell:
```powershell
docker run --rm -p 8501:8501 `
  --mount type=bind,source=C:\path\to\object-detection-app\models\faster_rcnn,target=/models/faster_rcnn `
  -e MODEL_NAME=faster_rcnn `
  tensorflow/serving
```

Verify the model is loaded and ready:
```bash
curl http://localhost:8501/v1/models/faster_rcnn
```

Expected response confirming the model is available:
```json
{
  "model_version_status": [{
    "version": "1",
    "state": "AVAILABLE",
    "status": { "error_code": "OK", "error_message": "" }
  }]
}
```

---

## Model Information

| Property             | Value                                  |
|----------------------|----------------------------------------|
| Architecture         | Faster R-CNN ResNet-50 FPN             |
| Dataset              | MS COCO 2017 (90 classes)              |
| Input size           | 640 × 640                              |
| Source               | TensorFlow 2 Model Zoo                 |
| Serving format       | TensorFlow SavedModel                  |
| Serving framework    | TensorFlow Serving (not Triton)        |
| Protocol             | REST (HTTP POST to port 8501)          |
| mAP (COCO)           | ~37% @ IoU 0.5:0.95                    |
| Confidence threshold | 0.5 — detections below 50% discarded  |

**Note on serving framework choice:**
TensorFlow Serving was chosen over NVIDIA Triton Inference Server for
this implementation. Both are valid options as stated in the brief.
TensorFlow Serving was selected because the Faster R-CNN model is
exported in TensorFlow SavedModel format, making TF Serving the most
natural and tightly integrated serving solution. TF Serving provides
native support for the SavedModel format, straightforward REST and gRPC
endpoints, and zero additional configuration overhead for TensorFlow
models. Triton would be the preferred choice in a multi-framework
environment where PyTorch, ONNX, and TensorFlow models need to be
served from a single server simultaneously.

**Note on communication protocol choice:**
REST was chosen over gRPC for communication between the Flask
application and TensorFlow Serving. Both protocols are supported by
TF Serving and both are valid options as stated in the brief. REST was
selected for the following reasons:

- REST uses standard HTTP POST requests with a JSON payload, making
  it straightforward to implement, debug, and inspect using standard
  tools such as curl and browser developer tools
- REST requires no additional dependencies or generated stub code —
  the Python requests library is sufficient, keeping the application
  lightweight and easy to understand
- For a single-model, single-client deployment such as this one, the
  performance advantage of gRPC is negligible. gRPC becomes the
  preferred choice in high-throughput production systems serving
  thousands of concurrent requests per second where binary
  serialisation and HTTP/2 multiplexing provide measurable latency
  improvements
- REST makes the communication layer transparent and easy to comment
  and explain, which is important for an assessed submission

gRPC would be the recommended protocol upgrade when deploying this
system to AWS with an Auto Scaling Group handling high concurrent load,
as described in the Future Work section.

---

## Troubleshooting

**Flask shows "Could not connect to TF Serving"**
- Ensure Docker Compose is running: `docker compose ps`
- Wait 30–60 seconds for TF Serving to fully load the model
- Check TF Serving logs: `docker compose logs tf-serving`

**First inference is very slow (5–10 seconds)**
- This is expected — it is the model warm-up on first use
- All subsequent requests will be significantly faster
- The latency drop is clearly visible on the metrics dashboard chart

**Port 5000 already in use**
- Change `"5000:5000"` to `"5001:5000"` in `docker-compose.yml`
- Access the app at `http://localhost:5001`

**GPU not detected**
- Ensure NVIDIA Container Toolkit is installed on the host
- Switch to CPU-only mode as described above

**No objects detected in my image**
- The confidence threshold is set to 50% — try an image with
  clearly visible objects such as people, cars, or animals
- Ensure the image is `.jpg`, `.jpeg`, or `.png` format

---

## Future Work — Cloud Deployment with AWS, Terraform and Ansible

The current implementation runs locally using Docker Compose. A natural
next step for production deployment would be to provision cloud
infrastructure using Terraform and deploy the system to AWS, with
Ansible handling server configuration management. The intended
architecture for this would include:

- **Terraform** — infrastructure as code to provision and manage all
  AWS resources reproducibly from a single configuration file.
  Running `terraform apply` would create the entire cloud environment
  including VPC, subnets, security groups, EC2 instance, S3 bucket,
  ECR registry, and load balancer in a single automated step

- **Amazon ECR** (Elastic Container Registry) — store the Flask and
  TensorFlow Serving Docker images in a private registry so the EC2
  instance can pull them at deployment time without requiring a local
  Docker build on the server

- **Amazon EC2 (g4dn.xlarge)** — GPU-enabled cloud instance to run
  the containers, providing consistent inference performance without
  dependency on local hardware. Terraform provisions the instance;
  Ansible then configures it automatically

- **Ansible** — configuration management to automate the setup of
  each EC2 instance immediately after Terraform provisions it.
  An Ansible playbook would install Docker, Docker Compose, and the
  NVIDIA Container Toolkit on the server, pull the application images
  from ECR, copy the docker-compose.yml, and start both containers.
  This removes all manual SSH steps and ensures every server is
  configured identically and reproducibly. Terraform builds the
  infrastructure, Ansible configures what runs on it — this clean
  separation of concerns mirrors the non-container deployment path
  described in the Coursework 1 system design, where Ansible was identified
  as the appropriate tool for server configuration management

- **Amazon S3** — store the Faster R-CNN SavedModel files remotely,
  mounted into the TF Serving container at runtime instead of a local
  volume. This decouples model storage from the server, making model
  updates possible without rebuilding the Docker image

- **Application Load Balancer** — expose the Flask application
  publicly over HTTPS with SSL termination, replacing direct access
  to port 5000 with a secure public endpoint

- **Auto Scaling Group** — automatically scale EC2 instances based on
  inference request load, replacing the Kubernetes HPA described in
  the Coursework 1 system design

- **CI/CD Pipeline** — automate the full build and deployment cycle
  using GitHub Actions. Every code push to the main branch would
  trigger a pipeline that runs tests, builds a new Flask Docker image,
  pushes it to ECR, and redeploys the container on EC2 without any
  manual steps. A separate ML pipeline using Kubeflow, as described
  in the Coursework 1 system design, would handle the model lifecycle —
  automatically retraining, evaluating, and promoting a new Faster
  R-CNN version to TensorFlow Serving when new labelled data becomes
  available. Together these two pipelines would implement the full
  Level 2 MLOps automation described in the Coursework 1 design

This cloud deployment path would realise the full production MLOps
architecture outlined in the Coursework 1 design, moving the system from a
local Docker Compose setup to a scalable, monitored, and publicly
accessible enterprise deployment.

---

## AWS Cost Considerations

Not all AWS services used in the proposed deployment are free. The
following breakdown covers what is available under the AWS Free Tier
and what incurs charges:

**Free Tier (12 months from account creation):**
- **Amazon ECR** — 500MB per month of private repository storage is
  free. Storing the Flask and TF Serving images would likely stay
  within this limit during development and testing
- **Amazon S3** — 5GB of standard storage, 20,000 GET requests, and
  2,000 PUT requests per month are free. Suitable for storing the
  Faster R-CNN model files during initial testing
- **Amazon VPC** — creating a VPC, subnets, and security groups
  is free. You only pay for resources running inside them

**Not free — charges apply:**
- **Amazon EC2 (g4dn.xlarge)** — GPU instances are not covered by
  the Free Tier. A g4dn.xlarge costs approximately $0.526 per hour
  on-demand in the eu-west-1 (Ireland) region. For development and
  demonstration purposes, the instance should be stopped when not
  in use to avoid unnecessary charges
- **Application Load Balancer** — costs approximately $0.008 per
  hour plus $0.008 per LCU (Load Balancer Capacity Unit) processed.
  Not covered by the Free Tier
- **Auto Scaling Group** — the Auto Scaling service itself is free
  but the EC2 instances it launches are charged at standard rates
- **Data transfer** — outbound data transfer beyond 1GB per month
  incurs charges. For an object detection application serving images
  this could accumulate with heavy usage

**Cost control recommendations:**
- Use `terraform destroy` when the infrastructure is not needed to
  stop all billable resources immediately
- Use EC2 Spot Instances instead of on-demand to reduce GPU instance
  costs by up to 70%
- Set AWS billing alerts to notify when monthly spend exceeds a
  defined threshold
- Use the AWS Pricing Calculator at calculator.aws to estimate costs
  before deployment
