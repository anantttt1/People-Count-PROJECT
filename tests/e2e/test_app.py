"""End-to-end tests in real Chromium. See harness.py for what is real and what is a stand-in.

  python -m pytest -q                       # all tests
  DOORWAY_Y4M=/path/doorway.y4m pytest -q   # also run the walking-through-a-door clip test
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pytest
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
MODELS = harness.PUBLIC / "models"
CONF = 0.35


# ----------------------------------------------------------------------------- fixtures / helpers
@pytest.fixture(scope="session")
def server():
    srv, bridge = harness.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", bridge
    srv.shutdown()


@pytest.fixture(scope="session")
def pw():
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    return {n: y4m_from_image(ASSETS / f"{n}.jpg", d / f"{n}.y4m") for n in ("bus", "zidane")}


def y4m_from_image(src: Path, dst: Path, frames: int = 30, fps: int = 10) -> Path:
    """A still photo as a looping 'camera' clip (Chrome can use a .y4m file as a fake camera)."""
    img = cv2.imread(str(src))
    h, w = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
    i420 = cv2.cvtColor(img[:h, :w], cv2.COLOR_BGR2YUV_I420).tobytes()
    with open(dst, "wb") as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F{fps}:1 Ip A1:1 C420jpeg\n".encode())
        for _ in range(frames):
            f.write(b"FRAME\n")
            f.write(i420)
    return dst


# Most tests want a known model, so they start with Accurate chosen (the test container has only 2 cores, which the app
# would otherwise read as a weak machine and start in Fast mode). Tests of the automatic choice pass pin=False.
PIN_JS = ("try { if (!localStorage.getItem('sv-people-counter-prefs')) "
          "localStorage.setItem('sv-people-counter-prefs', JSON.stringify({ quality: 'accurate', qualityChosen: true })); } catch (e) {}")


def launch(pw, y4m=None, fake_ui=True, fake_device=True, pin=True):
    args = []
    if fake_device:
        args.append("--use-fake-device-for-media-stream")
    if fake_ui:
        args.append("--use-fake-ui-for-media-stream")
    if y4m:
        args.append(f"--use-file-for-fake-video-capture={y4m}")
    b = pw.chromium.launch(args=args)
    if pin:
        orig_ctx, orig_page = b.new_context, b.new_page

        def new_context(*a, **k):
            c = orig_ctx(*a, **k)
            c.add_init_script(PIN_JS)
            return c

        def new_page(*a, **k):
            p = orig_page(*a, **k)
            p.context.add_init_script(PIN_JS)
            return p
        b.new_context, b.new_page = new_context, new_page
    return b


def watch(page):
    errors = []
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    return errors


def wait_count(page, expected, timeout=60, stable=2.0):
    """Wait until #count shows `expected` and stays there for `stable` seconds. Returns the seen counts."""
    seen, t0, since = [], time.time(), None
    while time.time() - t0 < timeout:
        v = page.inner_text("#count").strip()
        seen.append(v)
        if v == str(expected):
            since = since or time.time()
            if time.time() - since >= stable:
                return seen
        else:
            since = None
        page.wait_for_timeout(150)
    raise AssertionError(f"count never settled on {expected}; last values: {seen[-15:]}")


def green_pixels(page):
    return page.evaluate("""() => {
      const c = document.getElementById('overlay'); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 200 && d[i + 1] > 150 && d[i] < 90) n++; return n; }""")


def reference_boxes(model: str, image: Path, conf=CONF):
    """Independent Python/OpenCV/native-onnxruntime detection of persons (the tested server-version recipe)."""
    sess = ort.InferenceSession(str(MODELS / model), providers=["CPUExecutionProvider"])
    img = cv2.imread(str(image))
    h, w = img.shape[:2]
    gain = min(640 / w, 640 / h)
    rw, rh = round(w * gain), round(h * gain)
    left, top = (640 - rw) // 2, (640 - rh) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top:top + rh, left:left + rw] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0]
    out = out[(out[:, 5].astype(int) == 0) & (out[:, 4] >= conf)]
    return [dict(x1=float(np.clip((r[0] - left) / gain, 0, w)), y1=float(np.clip((r[1] - top) / gain, 0, h)),
                 x2=float(np.clip((r[2] - left) / gain, 0, w)), y2=float(np.clip((r[3] - top) / gain, 0, h)), score=float(r[4])) for r in out]


def iou(a, b):
    w = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    h = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - i)


# ----------------------------------------------------------------------------- 1. model accuracy in the browser code path
DETECT_JS = """async ({url, quality, conf}) => {
  const { Engine } = await import('/js/engine.js');
  const { Preprocessor, parseDetections } = await import('/js/detector.js');
  const { MODELS } = await import('/js/config.js');
  const engine = new Engine();
  const info = await engine.load(MODELS[quality]);
  const img = new Image(); img.src = url; await img.decode();
  const pre = new Preprocessor(640);
  const buf = engine.takeBuffer();
  const lb = pre.run(img, img.naturalWidth, img.naturalHeight, buf);
  const res = await engine.infer(buf);
  const dets = parseDetections(res.data, res.dims, lb, { minScore: conf });
  engine.dispose();
  return { dets, info, dims: res.dims };
}"""


@pytest.mark.parametrize("quality,model", [("accurate", "yolo26s.onnx"), ("fast", "yolo26n.onnx"), ("max", "yolo26m.onnx")])
@pytest.mark.parametrize("photo,expected", [("bus", 4), ("zidane", 2)])
def test_detection_matches_reference_and_finds_every_person(pw, server, quality, model, photo, expected):
    base, _ = server
    b = launch(pw)
    page = b.new_page()
    errors = watch(page)
    page.goto(f"{base}/__assets/blank.html")
    r = page.evaluate(DETECT_JS, {"url": f"{base}/__assets/{photo}.jpg", "quality": quality, "conf": CONF})
    b.close()
    assert not errors, errors
    assert r["info"]["isolated"] is True, "worker must be cross-origin isolated (COOP/COEP headers)"
    ref = reference_boxes(model, ASSETS / f"{photo}.jpg")
    assert len(r["dets"]) == len(ref) == expected, (len(r["dets"]), len(ref), expected)
    for d in r["dets"]:
        best = max(ref, key=lambda x: iou(d, x))
        assert iou(d, best) > 0.85, f"browser box differs from the reference: {d} vs {best}"
        assert abs(d["score"] - best["score"]) < 0.06


# ----------------------------------------------------------------------------- 2. the whole app, camera to count
@pytest.mark.parametrize("photo,expected", [("zidane", 2), ("bus", 4)])
def test_app_counts_people_from_the_camera(pw, server, clips, photo, expected):
    base, _ = server
    b = launch(pw, clips[photo])
    page = b.new_page(viewport={"width": 1366, "height": 768})
    errors = watch(page)
    page.goto(base + "/")
    seen = wait_count(page, expected)
    page.wait_for_timeout(1500)
    assert page.inner_text("#count").strip() == str(expected)
    assert page.inner_text("#peak").strip() == str(expected), f"count flickered above {expected}: peak={page.inner_text('#peak')}"
    assert page.inner_text("#status-text").startswith("Live")
    assert not page.is_visible("#veil")
    assert green_pixels(page) > 200, "no boxes drawn over the video"
    assert "fps" in page.inner_text("#speed")
    assert page.evaluate("crossOriginIsolated") is True
    page.screenshot(path=str(OUT / f"app-desktop-{photo}.png"))
    b.close()
    assert not errors, errors


def test_phone_layout_and_no_sideways_scroll(pw, server, clips):
    base, _ = server
    b = launch(pw, clips["bus"])
    ctx = b.new_context(**pw.devices["iPhone 13"])
    page = ctx.new_page()
    errors = watch(page)
    page.goto(base + "/")
    wait_count(page, 4)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    assert page.is_visible("#chip"), "count chip must show on top of the video on phones"
    assert page.inner_text("#chip-num").strip() == "4"
    page.screenshot(path=str(OUT / "app-phone-bus.png"), full_page=True)
    b.close()
    assert not errors, errors


# ----------------------------------------------------------------------------- 2b. the mode is chosen for the device
def checked_mode(page):
    return page.evaluate("[...document.querySelectorAll('input[name=quality]')].find(r => r.checked)?.value")


def test_phone_starts_in_fast_mode_and_offers_accurate_when_it_is_fast_enough(pw, server, clips):
    base, _ = server
    b = launch(pw, clips["bus"], pin=False)
    ctx = b.new_context(**pw.devices["iPhone 13"])
    page = ctx.new_page()
    errors = watch(page)
    page.goto(base + "/")
    assert checked_mode(page) == "fast"
    wait_count(page, 4)
    page.wait_for_function("document.getElementById('hint-text').textContent.includes('Accurate mode finds more people')", timeout=60000)
    page.click("#slow-fast")
    page.wait_for_function("document.getElementById('status-text').textContent.includes('Loading')", timeout=5000)
    wait_count(page, 4)
    assert checked_mode(page) == "accurate"
    page.reload()
    assert checked_mode(page) == "accurate", "a mode the person picked must be remembered"
    b.close()
    assert not errors, errors


def test_computer_starts_in_accurate_mode_and_an_explicit_choice_is_remembered(pw, server, clips):
    base, _ = server
    b = launch(pw, clips["zidane"], pin=False)
    ctx = b.new_context(viewport={"width": 1366, "height": 768})
    ctx.add_init_script("Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 8, configurable: true })")
    page = ctx.new_page()
    errors = watch(page)
    page.goto(base + "/")
    assert checked_mode(page) == "accurate"
    wait_count(page, 2)
    page.click("label:has(input[value=fast])")
    wait_count(page, 2)
    page.reload()
    assert checked_mode(page) == "fast"
    b.close()
    assert not errors, errors


def test_old_saved_accurate_setting_does_not_force_accurate_on_a_phone(pw, server, clips):
    """Earlier versions saved the default mode as if it were a choice; a phone must still get Fast."""
    base, _ = server
    b = launch(pw, clips["zidane"], pin=False)
    ctx = b.new_context(**pw.devices["iPhone 13"])
    ctx.add_init_script("try { localStorage.setItem('sv-people-counter-prefs', JSON.stringify({ quality: 'accurate', confidence: 0.35 })); } catch (e) {}")
    page = ctx.new_page()
    page.goto(base + "/")
    assert checked_mode(page) == "fast"
    b.close()


def test_slow_device_is_switched_to_fast_automatically_and_remembered(pw, server, clips):
    base, _ = server
    # pretend the Accurate model (38,291,130 bytes) needs about 1.2 s per detection on this device
    slow_shim = harness.SHIM.replace(
        "const res = await fetch('/__infer?model=' + this.len,",
        "if (this.len === 38291130) await new Promise((r) => setTimeout(r, 1200));\n      const res = await fetch('/__infer?model=' + this.len,")
    assert slow_shim != harness.SHIM
    b = launch(pw, clips["zidane"], pin=False)
    ctx = b.new_context(viewport={"width": 1366, "height": 768})
    ctx.add_init_script("Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 8, configurable: true })")
    page = ctx.new_page()
    errors = watch(page)
    page.route("**/vendor/ort/ort.wasm.min.js", lambda r: r.fulfill(status=200, content_type="text/javascript", body=slow_shim,
                                                                     headers={**harness.COMMON, "Cache-Control": "no-cache"}))
    page.goto(base + "/")
    assert checked_mode(page) == "accurate"
    page.wait_for_function("document.querySelector('input[value=fast]').checked", timeout=90000)
    page.wait_for_function("document.getElementById('hint-text').textContent.includes('Fast mode was switched on')", timeout=30000)
    assert page.is_visible("#slow-fast")
    page.reload()
    assert checked_mode(page) == "fast", "a device that was measured slow must start in Fast mode next time"
    b.close()
    assert not errors, errors

def test_fast_mode_switches_model_and_still_counts(pw, server, clips):
    base, _ = server
    b = launch(pw, clips["zidane"])
    page = b.new_page(viewport={"width": 1366, "height": 768})
    errors = watch(page)
    page.goto(base + "/")
    wait_count(page, 2)
    page.click("label:has(input[value=fast])")
    page.wait_for_function("document.getElementById('status-text').textContent.includes('Loading')", timeout=5000)
    wait_count(page, 2)
    assert page.inner_text("#status-text").startswith("Live")
    b.close()
    assert not errors, errors


def test_max_mode_switches_model_and_still_counts(pw, server, clips):
    base, _ = server
    b = launch(pw, clips["bus"])
    page = b.new_page(viewport={"width": 1366, "height": 768})
    errors = watch(page)
    page.goto(base + "/")
    wait_count(page, 4)
    page.click("label:has(input[value=max])")
    page.wait_for_function("document.getElementById('status-text').textContent.includes('Loading')", timeout=5000)
    wait_count(page, 4)
    assert page.inner_text("#status-text").startswith("Live")
    assert page.is_checked("input[value=max]")
    b.close()
    assert not errors, errors


def test_max_mode_failure_falls_back_to_accurate(pw, server, clips):
    base, _ = server
    b = launch(pw, clips["zidane"])
    ctx = b.new_context(viewport={"width": 1366, "height": 768}, service_workers="block")   # the SW would serve the model and bypass page.route
    page = ctx.new_page()
    page.route("**/models/yolo26m.onnx", lambda r: r.fulfill(status=404, body="nope"))
    page.goto(base + "/")
    wait_count(page, 2)
    page.click("label:has(input[value=max])")
    page.wait_for_function("document.getElementById('hint-text').textContent.includes('Max mode could not start')", timeout=30000)
    assert page.is_checked("input[value=accurate]")
    wait_count(page, 2)
    assert page.inner_text("#status-text").startswith("Live")
    b.close()


def test_stop_and_start_camera(pw, server, clips):
    base, _ = server
    b = launch(pw, clips["zidane"])
    page = b.new_page()
    errors = watch(page)
    page.goto(base + "/")
    wait_count(page, 2)
    page.click("#toggle-cam")
    page.wait_for_selector("#veil", state="visible")
    assert "Camera is off" in page.inner_text("#veil-title")
    assert page.inner_text("#count").strip() == "0"
    assert page.inner_text("#toggle-cam") == "Start camera"
    page.click("#toggle-cam")
    wait_count(page, 2)
    assert page.inner_text("#toggle-cam") == "Stop camera"
    b.close()
    assert not errors, errors


def test_camera_permission_denied_shows_help_and_retry(pw, server, clips):
    """Headless Chromium cannot show a permission prompt, so the person's click on "Block" is simulated with
    the exact error real browsers raise (NotAllowedError). Then access is "granted" and Try again must work."""
    base, _ = server
    b = launch(pw, clips["zidane"])
    page = b.new_page()
    errors = watch(page)
    page.add_init_script("""
      window.__deny = true;
      const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia = (c) => window.__deny
        ? Promise.reject(new DOMException('Permission denied', 'NotAllowedError')) : real(c);""")
    page.goto(base + "/")
    page.wait_for_function("document.getElementById('veil-title').textContent.includes('blocked')", timeout=15000)
    assert "Allow" in page.inner_text("#veil-text")
    assert page.is_visible("#veil-btn") and page.inner_text("#veil-btn") == "Try again"
    assert page.inner_text("#status-text") == "Camera off"
    assert page.inner_text("#toggle-cam") == "Start camera"
    page.evaluate("window.__deny = false")
    page.click("#veil-btn")
    wait_count(page, 2)
    assert not page.is_visible("#veil")
    b.close()
    assert not [e for e in errors if "NotAllowedError" not in e and "Permission denied" not in e], errors


def test_missing_camera_message(pw, server):
    base, _ = server
    b = launch(pw, fake_device=False, fake_ui=False)
    page = b.new_page()
    page.goto(base + "/")
    page.wait_for_function("!document.getElementById('veil-title').textContent.includes('Starting')", timeout=15000)
    assert page.inner_text("#veil-title") in ("No camera found", "Camera access is blocked")
    b.close()


def test_model_failure_is_reported_not_silent(pw, server):
    base, _ = server
    b = launch(pw)
    page = b.new_page()
    page.route("**/models/yolo26s.onnx", lambda r: r.fulfill(status=404, body="nope"))
    page.goto(base + "/")
    page.wait_for_function("document.getElementById('veil-title').textContent.includes('AI could not start')", timeout=20000)
    assert "404" in page.inner_text("#veil-text")
    assert page.inner_text("#status-text") == "AI error"
    b.close()


# ----------------------------------------------------------------------------- 3. install app / PWA
def test_manifest_icons_and_service_worker(pw, server):
    base, _ = server
    b = launch(pw)
    ctx = b.new_context()
    page = ctx.new_page()
    errors = watch(page)
    page.goto(base + "/")
    man = json.loads(page.evaluate("fetch('/manifest.webmanifest').then(r => r.text())"))
    assert man["display"] == "standalone" and man["start_url"] == "/" and man["name"] and man["short_name"]
    assert man["theme_color"] == man["background_color"] == "#101010"
    sizes = {(i["sizes"], i["purpose"]) for i in man["icons"]}
    assert ("192x192", "any") in sizes and ("512x512", "any") in sizes and ("512x512", "maskable") in sizes
    for icon in man["icons"]:
        w, h = map(int, icon["sizes"].split("x"))
        got = page.evaluate("""async (u) => { const i = new Image(); i.src = u; await i.decode(); return [i.naturalWidth, i.naturalHeight]; }""", icon["src"])
        assert got == [w, h], (icon, got)
    assert page.evaluate("document.querySelector('link[rel=manifest]').getAttribute('href')") == "/manifest.webmanifest"
    assert page.evaluate("document.querySelector('link[rel=apple-touch-icon]') !== null")

    page.wait_for_function("navigator.serviceWorker.ready.then(() => true)", timeout=15000)
    assert page.evaluate("navigator.serviceWorker.getRegistration().then(r => !!r && !!r.active)")
    page.reload()
    page.wait_for_function("navigator.serviceWorker.controller !== null", timeout=15000)

    # like a real visitor: the app starts and works online first (so everything it needs gets cached) ...
    page.wait_for_function("document.getElementById('status-text').textContent.startsWith('Live')", timeout=60000)
    # ... the AI model is in the cache, and then the app opens with no network at all
    page.wait_for_function("caches.keys().then(async ks => { for (const k of ks) { if (await (await caches.open(k)).match('/models/yolo26s.onnx')) return true; } return false; })", timeout=60000)
    ctx.set_offline(True)
    page.reload()
    assert "People Counter" in page.title()
    assert page.is_visible("#count")
    status = page.evaluate("fetch('/models/yolo26s.onnx').then(r => r.status)")
    assert status == 200
    b.close()
    # ignore the (expected) failed bridge calls once the network is cut
    assert not [e for e in errors if "__infer" not in e and "Failed to load resource" not in e], errors


def test_install_button_uses_the_browser_prompt_when_available(pw, server):
    base, _ = server
    b = launch(pw)
    page = b.new_page()
    page.goto(base + "/")
    assert page.is_visible("#install-btn")
    page.evaluate("""() => {
      const e = new Event('beforeinstallprompt', { cancelable: true });
      e.prompt = () => { window.__prompted = (window.__prompted || 0) + 1; return Promise.resolve(); };
      e.userChoice = Promise.resolve({ outcome: 'accepted', platform: 'web' });
      window.dispatchEvent(e); window.__evt = e; }""")
    page.click("#install-btn")
    page.wait_for_function("window.__prompted === 1")
    assert page.evaluate("window.__evt.defaultPrevented") is True
    assert not page.is_visible("#install-help[open]")
    page.wait_for_selector("#install-btn", state="hidden")
    b.close()


def test_install_button_shows_steps_when_there_is_no_prompt(pw, server):
    base, _ = server
    b = launch(pw)
    page = b.new_page()
    page.goto(base + "/")
    page.click("#install-btn")
    page.wait_for_selector("#install-help[open]")
    visible = page.evaluate("[...document.querySelectorAll('#install-help [data-platform]')].filter(e => !e.hidden).map(e => e.dataset.platform)")
    assert visible == ["desktop"]
    page.click("#install-help button")
    page.wait_for_selector("#install-help[open]", state="detached")
    # iPhone Safari: Share -> Add to Home Screen
    ctx = b.new_context(**pw.devices["iPhone 13"])
    p2 = ctx.new_page()
    p2.goto(base + "/")
    p2.click("#install-btn")
    p2.wait_for_selector("#install-help[open]")
    assert p2.evaluate("[...document.querySelectorAll('#install-help [data-platform]')].filter(e => !e.hidden).map(e => e.dataset.platform)") == ["ios"]
    assert "Add to Home Screen" in p2.inner_text("#install-help")
    b.close()


def test_install_button_hidden_when_already_installed(pw, server):
    base, _ = server
    b = launch(pw)
    ctx = b.new_context()
    ctx.add_init_script("Object.defineProperty(navigator, 'standalone', { get: () => true })")
    page = ctx.new_page()
    page.goto(base + "/")
    page.wait_for_timeout(500)
    assert not page.is_visible("#install-btn")
    b.close()


# ----------------------------------------------------------------------------- 4. optional: a person walking through a door
@pytest.mark.skipif(not os.environ.get("DOORWAY_Y4M"), reason="set DOORWAY_Y4M=/path/to/doorway.y4m")
def test_walking_clip_never_overcounts(pw, server):
    base, _ = server
    b = launch(pw, os.environ["DOORWAY_Y4M"])
    page = b.new_page(viewport={"width": 1366, "height": 768})
    errors = watch(page)
    page.goto(base + "/")
    seen = []
    t0 = time.time()
    while time.time() - t0 < 40:
        seen.append(int(page.inner_text("#count")))
        page.wait_for_timeout(100)
    b.close()
    assert not errors, errors
    assert max(seen) == 1, f"expected exactly one person at a time, saw counts {sorted(set(seen))}"
    assert 0 in seen, "the empty part of the clip must read 0 (no false positives)"


# ----------------------------------------------------------------------------- 5. resilience of the AI start-up
def test_ai_retries_with_one_thread_when_multithreading_cannot_start(pw, server, clips):
    """Pretend the browser has 8 cores and make the runtime refuse to start with more than one thread."""
    base, _ = server
    failing_shim = harness.SHIM.replace(
        "create: async (bytes) =>",
        "create: async (bytes) => { if (self.ort.env.wasm.numThreads > 1) throw new Error('pthread workers unavailable'); return new Session(bytes.byteLength); },\n    _unused: async (bytes) =>")
    b = launch(pw, clips["zidane"])
    ctx = b.new_context()
    ctx.add_init_script("Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 8 })")
    page = ctx.new_page()
    errors = watch(page)
    page.route("**/vendor/ort/ort.wasm.min.js", lambda r: r.fulfill(status=200, content_type="text/javascript", body=failing_shim,
                                                                     headers={**harness.COMMON, "Cache-Control": "no-cache"}))
    page.goto(base + "/")
    wait_count(page, 2)
    assert page.inner_text("#status-text").startswith("Live")
    b.close()
    assert not errors, errors
