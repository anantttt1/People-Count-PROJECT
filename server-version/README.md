> **Archived full-stack version.** This folder is the earlier FastAPI + WebSocket + Supabase build. It is **not** used by the
> Vercel site (which is the static app in `../public`) and can be deleted if you do not need it. Its commands below are meant to be
> run from inside this `server-version/` folder.

# Smart Vision AI - Real-Time People Counter

A web app that uses your camera **only after you allow it**, detects people with
**Ultralytics YOLO**, follows each person across frames with **ByteTrack**, and counts
**entries and exits** over a virtual line you can drag into place. A live dashboard shows
everyone in frame, the occupancy (entries minus exits) and capacity alerts. An analytics page
shows hourly, daily and weekly traffic, peak hours, session history and CSV exports.

There are no fake numbers. Every value on screen comes from real detections or from rows
stored in the database. No faces, identities, images or video are ever stored.

| Page | URL | What it does |
|------|-----|--------------|
| Landing | `/` | What the app does, how to use it, limits |
| Live counter | `/dashboard` | Camera, AI overlay, counting line, live stats, activity feed |
| Analytics | `/analytics` | Hourly / daily / weekly charts, peak hours, sessions, CSV export |
| Privacy | `/privacy` | How camera data is processed |

---

## Features

**Camera** - explicit permission prompt, front/rear and multiple-camera selection, laptop
and phone cameras, camera switching, resolution choice, start / pause / resume / stop,
clear messages when access is denied or the camera disconnects, live status lights and FPS.

**AI detection and tracking** - YOLO26 (person class only), bounding boxes with temporary
track IDs and optional confidence, ByteTrack tracking that holds IDs through short
occlusions, adjustable confidence / IoU / minimum person size / "remember" time.

**Counting** - drag the line or its ends (or nudge it with the arrow keys), swap the in/out
direction, count the body centre or the feet, duplicate-count protection, live occupancy
with maximum, reset with confirmation.

**Dashboard and analytics** - live count, entries, exits, occupancy, maximum occupancy,
detection / camera FPS, inference time, crowd density, activity feed, hourly chart.
On the analytics page: today's summary, hourly / daily / weekly charts, peak hours, session
history with per-session heatmap and occupancy chart, detection log, CSV exports.

**Advanced** - crowd density level, capacity limit with visual and optional sound alert,
occupancy heatmap, multiple named sessions, admin default settings, date-wise analytics.

**Security and privacy** - no face or identity recognition, frames processed in memory and
discarded, only numbers stored, optional access token login, strict origin / host checks,
CSP and security headers, rate-limited login, secrets only in `.env`, Supabase RLS.

## Technology

| Layer | Used |
|-------|------|
| Frontend | HTML5, CSS3, JavaScript (ES modules, no build step), Chart.js 4 |
| AI | Python, OpenCV, Ultralytics **YOLO26n** exported to ONNX (run with onnxruntime), ByteTrack |
| Backend | FastAPI, WebSocket (`/ws/stream`), uvicorn |
| Database | Supabase PostgreSQL (RLS), or a local SQLite file for zero-setup development |

PyTorch is **not** required: the default model is the official Ultralytics YOLO26n ONNX
export, which onnxruntime runs on any CPU. Optional PyTorch / GPU support is in
`requirements-ultralytics.txt`.

---

## Quick start (local, 5 minutes)

Needs **Python 3.10 or newer**, a webcam and a current browser. The automated and end-to-end
tests ran on **Python 3.13** in Chromium (Chrome / Edge engine). The code uses no 3.11+ only
features (checked statically), but Python 3.10 - 3.12 have not been run. The page uses only
standard APIs (`getUserMedia`, WebSocket, canvas), but Firefox and Safari have not been tested yet.

```bash
git clone https://github.com/anantttt1/People-Count-PROJECT.git
cd People-Count-PROJECT

python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env

python run.py
```

Open **http://localhost:8000**, click **Open live counter**, then **Start counting** and
allow camera access.

* On first start the backend downloads `yolo26n.onnx` (about 10 MB) from Ultralytics'
  GitHub releases into `models/`. The status light shows **AI model: Ready** when it has loaded.
  Offline machine? Put the file in `models/` yourself and set `ALLOW_MODEL_DOWNLOAD=false`.
* With the default `.env` the app listens on `127.0.0.1` only (this computer), needs no login
  and stores analytics in `data/smartvision.db` (SQLite).
* Browsers only allow the camera on `https://` pages or on `http://localhost`. To use a
  **phone** on your Wi-Fi you need HTTPS - see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#b-phones-and-other-devices-on-your-wi-fi-https).

### Using Supabase instead of SQLite

1. Create a project at [supabase.com](https://supabase.com).
2. **SQL Editor -> New query**, paste all of [`database/schema.sql`](database/schema.sql), **Run**.
3. **Project Settings -> API Keys**: copy the Project URL and a **secret** key (`sb_secret_...`)
   or the legacy `service_role` key.
4. In `.env`:
   ```ini
   STORAGE_BACKEND=supabase
   SUPABASE_URL=https://<your-project>.supabase.co
   SUPABASE_SERVICE_ROLE_KEY=sb_secret_...
   ```
5. Restart `python run.py`. The header status shows **Database: Supabase**.

The key stays on the server. Publishable / anon keys are refused at start-up, because RLS
blocks them from reading or writing anything.

## How to use it

1. **Name the location** (e.g. "Front door") and press **Start counting**. Allow the camera.
2. **Place the line** across the doorway: drag the orange line or its round ends. Arrow keys
   nudge it when the video is focused. Moving the line never creates counts.
3. **Check the direction** - the arrows labelled *In* and *Out* show which way counts as an
   entry. **Swap in / out** flips it.
4. Watch the boxes: each person has a temporary `#ID`. Crossing the line adds an **entry** or
   **exit** and an item in the activity feed.
5. **Settings** - confidence, low-confidence tracking threshold, IoU, minimum person size,
   how long a hidden person keeps their ID, body centre vs feet, capacity limit, confidence
   labels, sound alert. **Apply** changes the live session; **Save as default** stores them.
6. **Pause** stops sending frames; **Stop** ends the session and saves its totals.
   **Reset counters** (with confirmation) closes the session and starts a fresh one.
7. Open **Analytics** for charts, session history and CSV exports.

Tips for accurate counts: mount the camera above the doorway looking down, put the line
across the floor where people walk through, and keep the area well lit. Start counting
while the area is empty, because occupancy = entries - exits.

## How it works (short version)

```
Browser: camera -> <video> -> JPEG (<= 640 px wide) --WebSocket--> FastAPI backend
Backend: decode -> YOLO26 (person only) -> ByteTrack IDs -> line crossing -> counts
         frame discarded; result JSON goes back; numbers go to Supabase / SQLite
Browser: draws boxes, IDs, line and heatmap over the video; updates stats and charts
```

* **Detection** - YOLO26n finds people in each frame and gives a box and a confidence score.
* **Tracking** - ByteTrack predicts where each person moves (Kalman filter) and matches new
  boxes to existing people by overlap. Weak detections are used only to keep partly hidden
  people attached to their ID. This is what stops one person from being counted many times.
* **Counting** - each tracked person's anchor point (body centre or feet) is checked against
  the line. A count happens only when the point moves from one side to the other, within the
  drawn segment, outside a small dead zone around the line.

Full explanation, with thresholds and limitations:
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md). Module map and protocol:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations (please read)

* In **dense crowds** people hide each other, so some are missed or merged into one box.
* A person hidden for longer than the "remember" time (default 2 s) comes back with a new ID.
  If that happens exactly at the line, a crossing can be missed.
* **Low light, backlight, motion blur and very small or distant people** reduce accuracy.
* A camera looking **down** at the doorway works much better than a side view.
* There is deliberately **no re-identification**: the same person walking in twice is two
  entries. Nothing in the app can tell who someone is.
* Occupancy assumes the area was empty at the start. Compare with a manual count now and then.
* Detection runs on the backend's CPU (or GPU). Slow CPUs give lower detection FPS. The app
  drops frames instead of lagging behind.

## Testing

```bash
pip install -r requirements-dev.txt
python -m backend.tests.assets      # downloads test photos + the ONNX models (~20 MB)
pytest
```

112 automated tests cover real YOLO26 detection on real photos, the tracker, the line
counter, the full pipeline on a moving scene, storage (SQLite + Supabase API contract), the
REST API, the WebSocket protocol and the security rules. Browser testing with a fake camera
clip and a manual checklist are in [docs/TESTING.md](docs/TESTING.md).

## Deployment

[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers:

* **A.** your own computer (default),
* **B.** phones on your Wi-Fi with HTTPS (self-signed or mkcert certificate),
* **C.** a cloud server / VPS behind Caddy or nginx (automatic HTTPS, systemd service),
* **D.** Docker (Render, Railway, Fly.io, any Docker host),
* Supabase setup, the production checklist and GPU acceleration.

## Configuration

All settings live in `.env` (copy [`.env.example`](.env.example), every option is commented).
The most important ones:

| Variable | Default | Meaning |
|----------|---------|---------|
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Where the server listens. Anything other than 127.0.0.1 requires `ACCESS_TOKEN` |
| `ACCESS_TOKEN` | empty | Login token for the dashboard and API. Required in production or on a LAN |
| `SECRET_KEY` | empty | Signs login cookies. Required in production |
| `ENVIRONMENT` | `development` | `production` enforces HTTPS, token and secret key |
| `ALLOWED_HOSTS` / `ALLOWED_ORIGINS` | localhost | Host names and browser origins the server accepts |
| `STORAGE_BACKEND` | `sqlite` | `sqlite` or `supabase` |
| `YOLO_MODEL` | `yolo26n.onnx` | `yolo26s.onnx` is more accurate but about 3x slower on CPU |
| `YOLO_DEVICE` | CPU | `cuda` for an NVIDIA GPU (with `onnxruntime-gpu`) |

The app refuses to start with unsafe combinations (e.g. LAN access without a token,
production without HTTPS, a public Supabase key) and tells you what to fix.

## Project structure

```
backend/app/
  main.py               FastAPI app: pages, REST, WebSocket, security middleware
  config.py             .env settings + validation of unsafe configs
  security.py           login cookie, rate limit, origin / host checks, security headers
  schemas.py            validated settings and message models (pydantic)
  api/routes.py         REST endpoints (/api/...)
  services/             stream session pipeline, WebSocket protocol, persistence queue,
                        analytics aggregation, CSV export
  storage/              Store interface, SQLiteStore, SupabaseStore (PostgREST)
  vision/               detector (YOLO ONNX / Ultralytics / HOG fallback), Kalman filter,
                        ByteTrack tracker, line counter, heatmap, density, frame decoding
backend/tests/          pytest suite + real-people moving scene generator
database/schema.sql     Supabase tables, indexes, Row Level Security
frontend/               index / dashboard / analytics / privacy pages, CSS, JS modules,
                        Chart.js and fonts (served locally, no CDN)
docs/                   ARCHITECTURE, HOW_IT_WORKS, DEPLOYMENT, TESTING
run.py                  starts uvicorn with the settings from .env
Dockerfile              container image for cloud deployment
```

## Privacy

The camera starts only after you press **Start counting** and the browser asks for
permission. Frames are compressed in your browser, sent to *your* backend, analysed in
memory and discarded. There is no recording, no face detection, no face database and no
identity recognition. Track IDs are temporary numbers that reset with every session. Only
counts, timestamps, settings and a coarse 32 x 18 occupancy grid are stored. Full notice:
the `/privacy` page in the app.

## Credits

* Ultralytics YOLO26 / YOLO11 models (AGPL-3.0, see [ultralytics.com/license](https://www.ultralytics.com/license)).
* ByteTrack: Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
* Chart.js (MIT), Space Grotesk and JetBrains Mono fonts (SIL Open Font License) - licence files in `frontend/`.
