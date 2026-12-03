# Testing

Three levels: automated tests (pytest), a browser test with a fake camera clip, and a manual
checklist with a real camera. The AI is never mocked in the detection tests: they run the
real YOLO26 model on real photos of people.

## 1. Automated tests

```bash
pip install -r requirements-dev.txt
python -m backend.tests.assets      # once: downloads bus.jpg, zidane.jpg, yolo26n.onnx, yolo11n.onnx
pytest                              # or: pytest -q
```

Tests that need the photos or models **skip** (they don't fail) if `backend.tests.assets`
has not been run.

| File | Tests | What it proves |
|------|------:|----------------|
| `test_detector_onnx.py` | 8 | Real YOLO26 / YOLO11 ONNX on real photos: finds the 4 people in `bus.jpg` and 2 in `zidane.jpg`, returns only the person class, rejects non-detect models, falls back YOLO26 -> YOLO11 -> HOG |
| `test_tracker.py` | 10 | ByteTrack: stable IDs while people move, IDs kept through short occlusion (low-score boxes), no IDs from one-frame flickers, people entering at the frame edge, lost-track expiry |
| `test_line_counter.py` | 10 | Entry / exit direction, inverted direction, no double count when swaying on the line, crossings outside the segment ignored, moving the line never counts, diagonal lines, feet vs centre anchor |
| `test_pipeline_yolo.py` | 4 | Full pipeline with real YOLO on a moving scene made from real people: exactly 2 entries / 1 exit / occupancy 1 with 3 track IDs, at 30 fps and at ~10 fps; inverted direction; capacity alert events |
| `test_stream_session.py` | 5 | Live statistics, pause / resume, settings changes mid-session, snapshots, session summary |
| `test_vision_misc.py` | 8 | Heatmap grid, crowd density, Kalman filter, frame decoding limits |
| `test_storage.py` | 11 | SQLite store round trip, Supabase PostgREST requests against a mock server (headers for secret vs legacy keys, upserts, error classes), write queue retries / batching / bounds |
| `test_api.py` | 16 | REST endpoints, analytics numbers from stored events, CSV export, CORS, production config rules |
| `test_ws.py` | 8 | WebSocket protocol end to end with real YOLO: counts are persisted, pause / resume / reset / live config, protocol errors don't kill the session, session limit |
| `test_security.py` | 32 | Login, cookie signing / expiry / logout revocation, rate limit, origin and host checks, oversized / malformed JPEGs, config refusals (LAN without token, weak secrets, public Supabase keys ...) |
| **Total** | **112** | |

`test_api.py`, `test_ws.py` and most of `test_security.py` start the FastAPI app with
`TestClient`, so they need everything in `requirements-dev.txt` (FastAPI + httpx).

Run one area only: `pytest backend/tests/test_line_counter.py -q`, or by name:
`pytest -k capacity`.

## 2. Database schema check (Supabase)

1. Run `database/schema.sql` in the SQL Editor, then run it **again**. The second run must
   succeed too (the script is idempotent).
2. **Table Editor**: the four tables show *RLS enabled*.
3. The public key must get nothing. This must return an error such as
   *permission denied*, never rows:
   ```bash
   curl "https://<project>.supabase.co/rest/v1/sessions?select=id" -H "apikey: <publishable or anon key>"
   ```
4. Start the app with `STORAGE_BACKEND=supabase`, run a short counting session, stop it, and
   check that `sessions` and `events` have new rows and the Analytics page shows them.

## 3. Browser test with a fake camera (no need to walk in front of a webcam)

Chrome can use a video file as its camera. The repo can generate a clip from real people
(photo crops moving across the frame) that crosses the default counting line:

```bash
python -m backend.tests.assets                 # if not done yet (needs bus.jpg)
python -m backend.tests.scenes doorway.y4m     # ~200 MB raw video, 8.5 s, git-ignored
python run.py
```

Start a **separate** Chrome profile with the fake camera flags (a Chrome that is already open
ignores them):

```bash
# Windows (cmd)
"C:\Program Files\Google\Chrome\Application\chrome.exe" --user-data-dir=%TEMP%\sv-test ^
  --use-fake-ui-for-media-stream --use-fake-device-for-media-stream ^
  --use-file-for-fake-video-capture=%CD%\doorway.y4m http://localhost:8000/dashboard

# macOS
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --user-data-dir=/tmp/sv-test \
  --use-fake-ui-for-media-stream --use-fake-device-for-media-stream \
  --use-file-for-fake-video-capture="$PWD/doorway.y4m" http://localhost:8000/dashboard

# Linux
google-chrome --user-data-dir=/tmp/sv-test \
  --use-fake-ui-for-media-stream --use-fake-device-for-media-stream \
  --use-file-for-fake-video-capture="$PWD/doorway.y4m" http://localhost:8000/dashboard
```

Press **Start counting** and leave the line where it is. Expected:

* status lights: Camera *On*, AI model *Ready*, Server *Live*, Database *Local* / *Supabase*;
* boxes with IDs on each person, and *People in frame* never above 1;
* after one pass of the clip: **Entries 2, Exits 1, Inside now 1**, three items in the activity
  feed. Chrome loops the file, so every further pass adds +2 entries / +1 exit;
* **Stop**, then **Analytics**: today's totals match, and the session appears in history.

## 4. Manual checklist with a real camera

| # | Do this | Expected |
|---|---------|----------|
| 1 | Open `/dashboard`, press Start, **block** the camera in the browser prompt | Clear message on how to allow the camera; nothing else starts |
| 2 | Allow the camera | Live preview, Camera *On*, detection FPS shown |
| 3 | Walk through the line in the *In* direction, then back | Entry +1, then Exit +1; occupancy back to 0; one count per crossing |
| 4 | Stand on the line and sway | No extra counts |
| 5 | Drag the line ends to a new position (or arrow keys) | Line moves; no counts are created by moving it |
| 6 | Press **Swap in / out**, walk through again | Arrows flip; the same walk now counts the other way |
| 7 | Change camera (front / rear / other webcam) and resolution | Preview switches, counting continues, track IDs restart |
| 8 | **Pause**, walk through, **Resume** | Nothing counted while paused |
| 9 | Settings -> capacity 1, enable sound, two people walk in | Banner "Capacity exceeded", tab title "(!) Over capacity", tone; cleared when one leaves |
| 10 | Toggle **Heatmap** after a minute | Warm cells where people stood or walked |
| 11 | **Reset counters** -> confirm | Counters back to 0, a new session starts; the old one is saved |
| 12 | Unplug the webcam (or stop the server) during counting | Clear error / "reconnecting" banner; resumes when back |
| 13 | **Stop**, open Analytics, export events / sessions / daily CSV | Files download; numbers match the dashboard |
| 14 | Phone over HTTPS (DEPLOYMENT.md section B), rear camera | Same as above on mobile; layout fits the screen |

## 5. Accuracy check at your real location

Counting accuracy depends mostly on camera placement. Before relying on the numbers:

1. Mount the camera, draw the line, start a session.
2. Count by hand (tally counter or paper) for 10-15 minutes of normal traffic.
3. Compare entries / exits. If people are missed, raise the camera / look more downward,
   improve lighting, lower *confidence* a little or try `yolo26s.onnx`. If one person is
   counted twice, raise *lost track seconds* a little and make sure the line is not where
   people stop.

---

## Verification log

**Phase 10 - 1 Dec 2026** (cloud container, 2 CPU cores, Python 3.13, no GPU):

* `pytest`: **112 passed** (2 Dec 2026, Python 3.13), including the 40 tests that start the
  FastAPI app (`test_api`, `test_ws`, part of `test_security`). Package installs were blocked
  in that container, so FastAPI, httpx and their dependencies were run from their GitHub
  source checkouts on `PYTHONPATH`. A normal `pip install -r requirements-dev.txt` installs
  the released versions of the same packages.
* Real YOLO26n (2 Dec): 4 people found in `bus.jpg`, median 37 ms per frame. Moving
  real-people scene: 2 entries, 1 exit, occupancy 1, 28.6 FPS for the whole pipeline
  (detect + track + count, no browser).
* Browser end to end (2 Dec): the real server plus Chromium with the fake-camera clip from
  `backend.tests.scenes`. Camera permission granted, status lights green, live boxes, then
  **2 entries, 1 exit, 1 inside**, 179 frames processed, 17 FPS in the browser (inference
  ~51 ms while Chromium shared the same 2 cores), no console errors. After **Stop**, the
  session was stored as `completed` with the same totals.
* `python -m backend.tests.scenes` clip decoded back and counted with real YOLO: 2 / 1 / 1.
* `database/schema.sql` on PostgreSQL 16 with Supabase's roles, under both the old and the
  2026 default privileges: applies twice, stores rows from a real counting run as
  `service_role`, refuses every read and write by `anon` and `authenticated`. The pre-Phase-10
  schema failed under the 2026 defaults (*permission denied for table sessions*). Fixed by the
  explicit `grant ... to service_role`.
* `.env.example` and the deployment configs in DEPLOYMENT.md (LAN HTTPS, reverse proxy,
  Docker, platform) load through the real config validator. LAN without a token is refused
  as intended. The OpenSSL certificate command was run and the certificate loads.
* Not verified: `docker build` (no Docker daemon), Python 3.10 - 3.12 at run time (only
  checked statically for syntax and 3.11+ APIs), Firefox / Safari, real phones, and a real
  Supabase cloud project (the SQL was run on PostgreSQL 16 with Supabase's roles, and the
  REST calls against a mock server).

**Phases 5-9 - 28 Nov to 1 Dec 2026:** browser end-to-end runs in Chromium with a fake
camera: counting on the live dashboard, camera-denied message, reconnect after a server
restart, heatmap, capacity alert, phone-sized layouts. Security probes for login rate
limiting, logout revocation, proxy IP spoofing, oversized JPEGs and unsafe configs.
