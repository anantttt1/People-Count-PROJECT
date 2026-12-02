# How the AI detection, tracking and counting work

This explains what happens to every camera frame, which settings change what, and where the
system can go wrong. The code paths are named so you can follow along.

## 1. From camera to result

```
 browser                                   backend (one StreamSession per WebSocket)
 ───────                                   ─────────────────────────────────────────
 getUserMedia → <video>                    
 FrameGrabber: draw frame on a canvas,     
 scale to ≤ 640 px wide, JPEG q≈0.72  ──►  frames.decode_jpeg   (size + dimension limits)
                                           Detector.detect      → person boxes + scores
                                           ByteTracker.update   → boxes with stable IDs
                                           LineCounter.update   → entry / exit crossings
                                           Heatmap, density, capacity check
 overlay.js draws boxes, IDs, line,  ◄──   result JSON (normalised 0-1 coordinates)
 heatmap; dashboard updates numbers        frame array dropped - never written anywhere
                                           events / snapshots → PersistenceQueue → DB
```

**Flow control.** The browser sends the next frame only after the previous result has
arrived (stop-and-wait). On a slow CPU the detection FPS drops, but the counts never fall
behind the video, and there is no hidden backlog of frames. If a frame would be larger than
the server's limit (`MAX_FRAME_BYTES`), the browser lowers the JPEG quality and tries again
(`dashboard.js`).

**Why 640 px?** YOLO's input is 640 px, so a larger frame would only be downscaled again on
the server. Sending at most 640 px keeps each upload small: usually well under 100 kB, and
roughly 10-30 kB for a 640 x 360 image.

## 2. Detection - YOLO26 (`backend/app/vision/detector.py`)

The default model is **Ultralytics YOLO26n** (the "nano" size), the official ONNX export,
run with **onnxruntime**. ONNX files are plain data (unlike pickled `.pt` files they cannot
run code when loaded), and no PyTorch is needed.

Per frame:

1. **Letterbox** - the frame is resized so its longer side is 640 px (keeping its aspect
   ratio) and padded to a multiple of 32.
2. **Inference** - YOLO26 is an *end-to-end* model: it outputs up to 300 finished boxes
   `(x1, y1, x2, y2, score, class)`, so no separate non-maximum suppression (NMS) is needed.
   The fallback YOLO11 outputs raw candidate boxes, so NMS is applied with the **IoU** setting.
3. **Person class only** - every box that is not COCO class `person` is dropped. The class
   index is read from the model's own metadata, so a wrong model file is refused instead of
   silently counting cars.
4. **Scores** - boxes below the **low-confidence** threshold (default 0.15) are dropped.
   Boxes between low-confidence and **confidence** (default 0.40) are kept only to help the
   tracker (step 3 below). They can never start a new person.
5. **Minimum size** - people shorter than **min box height** (default 3 % of the frame
   height) are ignored, which removes tiny far-away detections and posters.

Measured on the cloud test machine (2 CPU cores, no GPU): about **40 ms per frame** for
YOLO26n at 640 px. The full pipeline (decode + detect + track + count) ran at about **25 FPS**
on the test scene. Browser round trips add network and JPEG time on top.

**Model choices** (`YOLO_MODEL` in `.env`): `yolo26n.onnx` (default, fastest),
`yolo26s.onnx` (more accurate, about 3x slower on CPU), `yolo26m.onnx` (GPU recommended),
or your own export. If the main model fails to load, `YOLO_FALLBACK_MODEL` (YOLO11n) is
tried. If no YOLO model works, OpenCV's HOG person detector can run instead
(`ALLOW_HOG_FALLBACK`). It is much weaker, so the dashboard shows a warning.

## 3. Tracking - ByteTrack (`backend/app/vision/tracker.py`, `kalman.py`)

Detection alone only says "there are 3 people in this frame". To count crossings we need
to know that the box at the door now is the *same* person as the box a step earlier.
That is tracking. Every counting session has its own tracker, so two browsers never mix IDs.

Each frame:

1. **Predict** - every known person has a Kalman filter that models the box centre, aspect
   ratio and height plus their velocities. It predicts where each box should be now.
2. **First match (strong boxes)** - boxes with score ≥ confidence are matched to the
   predictions by overlap (IoU), using the Hungarian algorithm for the best overall pairing.
3. **Second match (weak boxes)** - people who were not matched get a second chance with the
   weak boxes (low-confidence ≤ score < confidence). When someone is partly hidden their score
   drops. This step keeps them attached to their ID instead of losing them. This is the key
   idea of ByteTrack.
4. **Lost tracks** - a person with no match is marked *lost* and kept for
   **lost track seconds** (default 2 s). If they reappear near the predicted position in time,
   they get the **same ID** back. After that they are forgotten.
5. **New people** - only strong boxes can start a track, and a new track must be matched
   again in the next frame before it is shown or counted. One-frame false detections never
   appear.

IDs are plain counters (`#1`, `#2`, ...) that restart with every session. No appearance
features, face data or embeddings are used, so the tracker cannot recognise a person who
leaves and comes back later. That is a deliberate privacy choice.

## 4. Entry and exit counting (`backend/app/vision/line_counter.py`)

The counting line is stored as two end points in 0-1 coordinates, so it fits any
resolution. For each tracked person:

1. **Anchor point** - the body centre (default) or the feet (bottom centre of the box).
   Feet work better when the camera looks down at the floor and the line is drawn on it.
2. **Side of the line** - the sign of the 2-D cross product tells whether the point is on
   one side of the line or the other.
3. **Dead zone (hysteresis)** - a point closer to the line than 1.5 % of the frame diagonal
   counts as "on the line" and never changes the recorded side. A person standing on the
   line and swaying is not counted again and again.
4. **Count on a real flip only** - a crossing is counted only when a person's stable side
   changes from one side to the other. To be counted again in the same direction they must
   first cross back, which is then an exit. One walk-through equals one count.
5. **Inside the segment** - the crossing point must lie on the drawn segment (with a 5 %
   tolerance), not on its infinite extension. People walking past the end of the line are
   ignored.
6. **Direction** - for a line drawn left to right, moving *down* the image is an **entry**
   by default. **Swap in / out** (`invert_direction`) reverses this. The *In* / *Out* arrows on
   the overlay always show the current direction.
7. **Moving the line never counts** - when the line, direction or anchor changes, every
   person's side is re-learned from scratch.

```
Current occupancy = total entries − total exits
```

The app also tracks **maximum occupancy** and **peak people in frame**. *People in frame*
(what the camera sees now) is different from *occupancy* (how many are inside, from the
crossings). If counting starts while people are already inside, occupancy is too low by that
number, and it can even go negative. Start counting with the area empty, or reset when it is.

## 5. Crowd density, heatmap and capacity

* **Density** (`density.py`) - the share of the frame covered by people, measured on a
  96 x 54 mask so overlapping boxes are not counted twice. Below 15 % = *low*, 15-35 % =
  *moderate*, above 35 % = *high*. These are rule-of-thumb levels for a doorway or room camera.
* **Heatmap** (`heatmap.py`) - each frame adds one hit to the cell (of a 32 x 18 grid) under
  every tracked person's anchor point. It shows *where* people spend time, never who they are.
  It is the only spatial data stored (once per session).
* **Capacity** - when occupancy goes above the limit, a `capacity_exceeded` event is stored,
  a "Capacity exceeded" banner appears over the video, the browser tab title shows
  "(!) Over capacity" and (if enabled in Settings) a short tone plays. When occupancy drops back
  to the limit or below, `capacity_cleared` is stored and the banner goes away.

## 6. What gets stored, and the analytics

Only these rows are written (see `database/schema.sql`):

* `sessions` - name, start / end, totals, max occupancy, peak live count, settings, heatmap grid.
* `events` - `entry` / `exit` / `capacity_exceeded` / `capacity_cleared`, time, occupancy after.
* `occupancy_snapshots` - every 30 s: average and max people in frame, occupancy, FPS.
* `app_settings` - admin defaults.

Writes go through an async queue with batching and retries, so a slow or briefly
unreachable database never slows down detection. Every chart on the analytics page (hourly,
daily, weekly, peak hours) is computed on the server from these rows, in your browser's time
zone. The CSV exports contain the same rows, so any number can be checked.

## 7. Limitations

| Situation | What happens | What helps |
|-----------|--------------|------------|
| Dense crowd, people overlapping | Hidden people are missed; two close people may become one box | Higher camera looking down; `yolo26s` |
| Person hidden longer than *lost track seconds* | Comes back with a new ID; a crossing during that time is missed | Raise *lost track seconds* (more risk of ID swaps); better angle |
| Two people crossing side by side, touching | IDs can swap. Counts usually stay right because both cross the same way | Camera above the door |
| Low light, backlight, motion blur | Lower scores, missed people | Light the area; avoid pointing at windows |
| Very small / distant people | Below the size filter or not detected | Move the camera closer; lower *min box height* |
| Very low FPS (slow CPU, fast walkers) | A person can move too far between frames for the tracker to match them | GPU, `yolo26n`, smaller resolution |
| Line drawn where people stand or queue | Swaying around the line is absorbed by the dead zone, but loitering on the line is noisy | Draw the line where people walk *through* |
| Same person walks in twice | Two entries (no re-identification, by design) | - |
| Mirrors, posters, TV screens with people | May be detected as people | Raise *min box height* or confidence; keep them out of view |

Test the counter against a manual tally at your real location before relying on the numbers.
Accuracy depends much more on camera placement than on any setting.

## 8. Privacy by design

* No face detection, face recognition, re-identification or appearance features anywhere.
* Frames live only in memory for the time of one inference and are then dropped.
  Nothing is recorded.
* Only the numbers listed in section 6 are stored. No IP addresses or user data.
* Run the backend on your own machine or LAN and the video never leaves your network.
