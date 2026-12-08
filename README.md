# Video Semantic Search & Object Tracking Pipeline

## Overview
This project provides an end-to-end pipeline for video object tracking, multimodal vector indexing, and interactive semantic search:
1. **Object Detection & Tracking (`tracker.py`)** — Detects and tracks objects across video frames, saving cropped object images and frame-level bounding-box metadata.
2. **Multimodal Embedding & Indexing (`stored.py`, `core/embed.py`)** — Encodes each tracked object image using `google/embeddinggemma-2` and indexes it into Qdrant (`cve-detection`).
3. **Interactive Dashboard & REST API (`services/api.py`)** — Serves a FastAPI web dashboard with a fixed video segment player, sticky search/filter bar, analytics charts, and real-time bounding-box overlays.

---

## Demo
Example output of the dashboard and semantic search pipeline:

<video src="assets/demo.mp4" controls width="100%"></video>

If the video player does not render in your viewer, open [assets/demo.mp4](assets/demo.mp4) directly.

---

## Input Video
- **Sample video:** `tests/walking.mp4`
- **Source:** [YouTube](https://youtu.be/YzcawvDGe4Y)

## Architecture Diagram
```text
tests/walking.mp4
   │
   ▼  (1) Object Detection & Tracking [tracker.py]
output/
 ├── tracking.json          # track metadata (start, end, duration, frame_logs)
 └── <class>_<id>.jpg       # best cropped object image per track ID
   │
   ▼  (2) Multimodal Embedding & Indexing [stored.py -> core/embed.py]
Qdrant (collection: "cve-detection", model: "google/embeddinggemma-2")
   │
   ▼  (3) Semantic Search & Analytics Dashboard [services/api.py]
Web UI (/) & REST API (/api/*)
```

---

## Project Structure
```text
├─ tracker.py                      # Video object detection & tracking (YOLO + ByteTrack)
├─ stored.py                       # Batch indexer: reads output/tracking.json -> Qdrant
├─ config.py                       # Model and detection threshold configuration
├─ core/
│   ├─ detect.py                   # Ultralytics YOLO detection/tracking wrapper
│   ├─ embed.py                    # SentenceTransformer + QdrantClient wrapper
│   ├─ segment.py                  # Segmentation module
│   ├─ inferencer.py               # Inference pipeline helpers
│   └─ schemas.py                  # Pydantic schemas
├─ utils/                          # Visualization, cropping, threaded video stream
├─ services/
│   ├─ api.py                      # FastAPI server (Dashboard UI & REST API)
│   ├─ templates/
│   │   ├─ index.html              # Main dashboard layout shell
│   │   └─ partials/
│   │       ├─ header.html         # Top bar, mode badge, Health/API links
│   │       ├─ player_panel.html   # Fixed video player, BBox canvas, playback controls
│   │       ├─ search_form.html    # Sticky semantic query, class, limit & time filters
│   │       ├─ kpi_cards.html      # Tracked objects, detections, classes & stream KPIs
│   │       ├─ analytics_panel.html# Activity timeline & top object classes charts
│   │       └─ results_gallery.html# Track cards gallery & track detail inspect modal
│   └─ static/
│       ├─ css/dashboard.css       # Fixed-header/player split layout & dark theme styles
│       └─ js/dashboard.js         # Segment playback, BBox canvas loop, modal & charts
├─ tests/
│   ├─ walking.mp4                 # Default sample video
│   └─ test_api.py                 # Unit tests for dashboard routes, API & static mounts
├─ docker-compose.yml              # Infrastructure stack (qdrant, mlflow, prometheus, grafana, …)
├─ assets/
│   └─ demo.mp4                    # Demo video showing pipeline & dashboard output
└─ README.md                       # Project documentation
```

---

## Prerequisites
- **Python / Conda:** Python 3.12 environment (e.g. `vms` or `counting`):
  ```bash
  conda create -n vms python=3.12
  conda activate vms
  ```
- **GPU + CUDA:** Required by `tracker.py` for YOLO inference.
- **Docker & Docker Compose:** Required to run Qdrant (and optional MLOps services).
- **Python Dependencies:** Install with `pip install -r requirements.txt` (includes `ultralytics`, `torch`, `sentence-transformers[image]`, `qdrant-client`, `fastapi`, `uvicorn`, `jinja2`, `opencv-python`, `loguru`, `pydantic`).

---

## Docker Setup
1. Copy the example environment file and adjust variables if needed:
   ```bash
   cp .env.example .env
   ```
2. Start the required containers (minimum `qdrant` for semantic search; add `mlflow` or others as needed):
   ```bash
   docker compose up -d qdrant mlflow
   # or start the full stack
   docker compose up -d
   ```
3. Default service URLs:
   - **Qdrant:** `http://localhost:6333` (gRPC: `6334`)
   - **MLflow:** `http://localhost:5000`
   - **Prometheus:** `http://localhost:9090`
   - **Grafana:** `http://localhost:3000`
   - **Portainer:** `http://localhost:9443` / `8000`

---

## 1. Generate Dataset with `tracker.py`
`tracker.py` reads `tests/walking.mp4`, runs YOLO object detection and ByteTrack across frames on CUDA, saves the highest-area cropped image per track to `output/<class>_<id>.jpg`, and logs full track metadata to `output/tracking.json`.

```bash
conda activate vms
python tracker.py
```
Press **`q`** in the OpenCV preview window to stop early — tracks recorded up to that point are still saved to `output/tracking.json`.

### Dataset Output
- `output/<class>_<id>.jpg` — cropped object snapshot per track ID.
- `output/tracking.json` — JSON dictionary keyed by `track_id` containing:
  - `name`: detected object class (e.g., `person`, `backpack`, `car`)
  - `start`, `end`: ISO timestamps of first and last appearance
  - `duration`: track duration in seconds
  - `frame_count`: number of tracked frames
  - `min_conf`, `max_conf`: confidence range
  - `filename`: path to the cropped image
  - `frame_logs`: per-frame `{ "idx", "bbox": { "x1", "y1", "x2", "y2" } }` used for real-time bounding-box rendering in the dashboard

---

## 2. Index Dataset into Qdrant (`stored.py` / `core/embed.py`)
After generating `output/tracking.json` and the cropped images, encode every track image using `Embedding` (`google/embeddinggemma-2`) and store the vectors + payloads in Qdrant collection `cve-detection`:

```bash
conda activate vms
python stored.py
```

---

## 3. Run the Dashboard Service (`services/api.py`)
Ensure the `qdrant` container is running, then launch the FastAPI server from the repository root:

```bash
conda activate vms
uvicorn services.api:app --host 0.0.0.0 --port 5296 --reload
```

Open in your browser:
- **Dashboard UI:** `http://localhost:5296`
- **OpenAPI (Swagger) Docs:** `http://localhost:5296/docs`

### Dashboard Features
- **Fixed Top Player & Sticky Search Bar:** The **Video Segment Player & BBox Overlay** and **Search & Filter** panel remain fixed at the top of the viewport, while KPI cards, analytics charts, and the results gallery scroll smoothly underneath. Clicking **▶ Play Track** on any card plays the segment immediately without scrolling back up.
- **Overview & Browse Mode (`GET /`):** Displays dataset KPIs, a clickable 12-bucket **Activity Timeline** (jumps playback to that time offset), clickable **Top Object Classes** bars (filters by class), and a gallery of tracked objects.
- **Semantic Search Mode (`GET /?query=...`):** Natural-language search over Qdrant embeddings (e.g., `"person carrying a bag"`, `"person wearing blue"`, `"car on the street"`) with class, result-limit, and start/end timestamp filters plus quick-query chips.
- **Real-Time BBox Overlay & Inspect Modal:** Draws synchronized bounding boxes over the video via `<canvas>`, supports `0.5x`–`2.0x` playback speed, and provides an **Inspect** modal with full track metadata.

---

## API Endpoints
| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| `GET` | `/` | Dashboard HTML page (Overview or Semantic Search mode) |
| `GET` | `/api/health` | Service health check (video stream, tracking store, and Qdrant status) |
| `GET` | `/api/stats` | Aggregate statistics (track count, class distribution, 12 timeline buckets) |
| `GET` | `/api/search` | Semantic search (`query`, `limit`, `start`, `end`, `class_name`, `min_score`) |
| `GET` | `/api/tracks` | List & filter tracks from `output/tracking.json` (`class_name`, `sort_by`, `offset`, `limit`) |
| `GET` | `/api/tracks/{track_id}` | Detailed metadata and `frame_logs` for a single track |

---

## Testing
Run the dashboard unit test suite (`tests/test_api.py`):
```bash
conda activate vms
python tests/test_api.py -v
```
All **7/7** unit tests verify HTML rendering, blank/invalid date filter handling, `/api/stats`, `/api/tracks`, `/api/tracks/{track_id}`, mocked Qdrant `/api/search` + `/api/health`, and static file mounts (`/output/`, `/static/css/dashboard.css`, `/static/js/dashboard.js`).
