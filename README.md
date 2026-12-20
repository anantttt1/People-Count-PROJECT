# Smart Vision AI - People Counter

Open the page, the camera starts, and it shows **how many people are in view, live**. That is all it does.

- **Runs entirely in the browser.** The AI (YOLO26 person detector) runs on the visitor's own device. No server, no database, no account.
- **Nothing is uploaded or saved.** Video never leaves the page. (Only four display preferences, such as "Fast mode", are remembered in the browser.)
- **Install app button** - installs it like a normal app (Chrome, Edge, Android; Safari shows the "Add to Home Screen" steps).
- **Static site**, so it deploys to Vercel for free with no settings.

## How the count stays accurate

1. Every camera frame is fitted into the model's 640 x 640 input without stretching (letterbox), exactly like Ultralytics does.
2. **YOLO26** looks for the *person* class only (standing, walking, **seated** or partly hidden people are all "person" to the model). Three models ship with the app: **Accurate** (YOLO26s, default), **Fast** (YOLO26n, for slow phones) and **Max** (YOLO26m, 82 MB, for fast laptops/PCs). The app suggests Fast on a slow device and suggests Max on a fast one; if Max cannot start it falls back to Accurate by itself.
3. A small **ByteTrack-style tracker** gives each person a temporary id and makes the number steady. It decides "is this really a person?" from **several frames of evidence**, not one frame:
   a very confident box (65%+ with the default slider) counts at once; otherwise a box must be seen again and again with enough combined confidence, and must have reached the confidence slider value at least once (so weak shadows/objects that never look like a person stay out);
   a weak detection still keeps an already-confirmed person (a seated person half hidden behind a desk is held); a person missed for a frame or two stays counted;
   fast movers are re-matched by distance so nobody is counted twice; duplicate boxes on one person are merged.
4. The count is **people visible right now**. There are no faces, no identities, only temporary numbers in memory.

**Which mode starts?** The app picks by itself: phones and very weak machines start in **Fast**, laptops/PCs in **Accurate**.
It then watches its own speed: if Accurate is too slow and you never picked a mode, it switches to Fast (and remembers that for this device);
if Fast runs smoothly on a phone it offers Accurate; on a fast PC it offers Max. Only a mode you pick yourself is remembered as your choice.

Settings: *Accuracy* (Accurate / Fast / Max), *Minimum confidence* (default 35%), boxes on/off, mirror on/off.

**Limits, honestly:** very small or far away people, people who are mostly hidden, and very dark or blurry scenes can be missed or merged. Best results: whole body in view, decent light, camera not too far away. The model sees a 640 px picture, so in a very wide shot far people become only a few pixels.

## Deploy to Vercel (about 2 minutes)

1. Go to <https://vercel.com/new> and import the GitHub repo **anantttt1/People-Count-PROJECT**.
2. Leave every setting as it is (Framework Preset: **Other**, Root Directory: empty, no overrides). `vercel.json` already tells Vercel what to do: `npm install`, then `npm run build`.
3. Press **Deploy**. Open the address Vercel gives you (it is `https`, which cameras require), allow the camera, done.

What `npm run build` does (`scripts/build.mjs`):

- `scripts/copy-ort.mjs` copies the ONNX Runtime Web files from `node_modules` into `public/vendor/ort/`, so the site serves everything itself (no CDN, works offline). If a file is missing, the build **fails with a clear message** instead of deploying a broken site.
- It assembles the finished site in `dist/` **and** in Vercel's "Build Output API" layout (`.vercel/output/static` + `config.json`), so Vercel finds the site whichever way it looks. The headers from `vercel.json` are carried into `config.json` by `scripts/output-config.mjs` (a test checks they match).
- It prints where everything was written, so the Vercel build log shows exactly what is deployed.

`vercel.json` also sets the headers that allow multi-threaded WebAssembly (`Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy`) and long caching for the model.

### If Vercel says "No Output Directory named ... found"

The build log line `[build] dist/ is ready` means the site was built; the error means Vercel looked for it in a different place. Check in the Vercel dashboard, Project -> Settings -> Build and Output Settings:

1. **Output Directory, Build Command, Install Command**: all three overrides must be **off** (the grey default), `vercel.json` sets them.
2. **Framework Preset**: Other.
3. **Root Directory**: empty (or `./`). Not `public`, not a sub-folder.
4. Still failing? Send me the lines starting with `[build]` from the log (they show the folders), or delete the Vercel project and import the repo again (that clears every old setting).

### First minute after deploying: check that it works

Open the site on your laptop or phone. You should see, in the top bar, **"Loading AI..."** (first visit only, about 38 MB) and then **"Live · N fps"** with boxes on people.
If it says **"AI error"**, the message in the video area says why. Send me that text and I will fix it.

## Run it on your computer

```
npm install
npm run build      # copies the AI runtime into public/vendor/ort
npm start          # http://localhost:3000  (localhost is allowed to use the camera)
```

## Tests

```
npm test           # 40 Node unit tests: pre/post-processing, tracker, error messages, build + dev-server scripts
python -m pytest   # 25 browser tests in real Chromium (needs python, playwright, onnxruntime, opencv, numpy)
```

The browser tests run the real app (camera, worker, tracker, UI, install button, service worker, offline) with a fake camera that plays a photo,
and compare the browser's detections with an independent Python reference on the same model file.
**One piece is a stand-in in the tests:** the container this was built in could not install `onnxruntime-web`, so `tests/e2e/harness.py` swaps it for native onnxruntime running the **same `.onnx` files**.
The real `onnxruntime-web` is installed by Vercel's `npm install`.

What the tests showed (Chromium, fake camera playing still photos): `bus.jpg` -> **4 people**, `zidane.jpg` -> **2 people**, with both models, and the browser's boxes match the reference (IoU > 0.85, scores within 0.06).
Count never flickered above the true number; the "walking through a doorway" clip never counted more than one person and read 0 when nobody was there.

### Accuracy measurements (offline benchmark)

Measured with the same `.onnx` files on the 128 COCO images of `coco128` (261 labelled people; people smaller than 8% of the frame height are not required;
a detection counts if IoU >= 0.5; 67 images contain nobody). It is a hard, crowded benchmark, so real rooms usually score higher.

| Setup | Precision | Recall | F1 |
|---|---|---|---|
| Fast (n), single frame | - | - | 0.79 |
| Accurate (s), single frame | 0.87 | 0.77 | 0.82 |
| **Max (m)**, single frame | 0.89 | 0.83 | **0.86** |
| Accurate + tracker (6 video frames) | - | - | 0.85 |
| Max + tracker (6 video frames) | - | - | 0.87 |

- The big lever is the model size: Max finds about 8 more people out of every 100 than Accurate.
- The multi-frame tracker adds 1-2 points on top without any extra compute.
- Seated-looking people (wide, short boxes) are found about as often as standing people (roughly 80%).
- On images with nobody in them, only 1 of 67 produced a false alarm.
- **Weak spot:** people far away (smaller than ~12% of the frame height) are found only 30-50% of the time. Move the camera closer / use the zoom, or use Max mode.
- Tried and not adopted (more cost than gain): tiled inference (finds more small people but adds false alarms), horizontal-flip averaging, pose-keypoint verification.

### Not verified yet (needs a real deployment / real devices)

- The real `onnxruntime-web` runtime (see above) - the app retries with a single thread if multi-threading cannot start, and shows a readable error otherwise.
- Vercel deployment itself, Firefox and Safari, real phones and real cameras, and the real browser install prompt (the code path is tested with a simulated prompt).
- Accuracy in *your* rooms. Please count by hand a few times against the screen. If it misses people, try Max mode (laptop) and lower the confidence to 25-30%.
- Speed: depends on the device (laptops: a few frames per second or better; phones: slower, use Fast mode).

## Files

```
public/                 the website source; `npm run build` turns it into dist/ (what Vercel serves)
  index.html, css/, js/  UI, camera, AI worker, tracker, install button
  models/                yolo26s.onnx (38 MB), yolo26n.onnx (10 MB), yolo26m.onnx (82 MB)
  sw.js, manifest.webmanifest, icons/   installable app + offline
scripts/                 build.mjs + copy-ort.mjs + output-config.mjs (build), dev-server.mjs (local), make-icons.py
tests/unit, tests/e2e    tests
vercel.json, package.json
server-version/          the earlier FastAPI + Supabase build (not used by Vercel; safe to delete)
```

## Models and licences

| File | Size | SHA-256 |
|---|---|---|
| `yolo26s.onnx` | 38,291,130 bytes | `d26b65c432111eb95798cd2320603d4d75627605dbec6c6b7f98c499a80e7321` |
| `yolo26n.onnx` | 9,941,957 bytes | `2e947b787d9e787b93a16772a5f55b1d4d8c4d86f53146149c5d6a642442d6f7` |
| `yolo26m.onnx` | 81,963,157 bytes | `5631854916f5d8418169580cde05647f3a1483b21a5026567f122c1fedab973d` |

All three are official Ultralytics YOLO26 exports (<https://github.com/ultralytics/assets/releases/tag/v8.4.0>), licensed **AGPL-3.0**.
The website does not link to this repo. The repo itself is public, so the code can be read on GitHub.

**Licence note:** AGPL-3.0 asks that people who use a network service built on the model can get to its source. Without the link on the page that is no longer obvious; for a clean position either put the link back or get an Ultralytics enterprise licence (or use a permissively licensed detector). For a personal or college demo the practical risk is low, but it is there.

**Hiding code:** a website's JavaScript and the `.onnx` model are downloaded by every visitor's browser, so anyone can read or copy them with the browser's developer tools; that cannot be prevented.
ONNX Runtime Web is MIT licensed. Fonts: Space Grotesk and JetBrains Mono (SIL OFL, in `public/fonts`).
