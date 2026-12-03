// Camera access. getUserMedia is only ever called from a user action (the Start button),
// so the browser's permission prompt always appears in context and nothing runs silently.

export const RESOLUTIONS = {
  "640x480": { width: 640, height: 480 },
  "1280x720": { width: 1280, height: 720 },
  "1920x1080": { width: 1920, height: 1080 },
};

export class CameraError extends Error {
  constructor(title, help, name) {
    super(title);
    this.title = title;
    this.help = help;
    this.name = name || "CameraError";
  }
}

export function cameraSupport() {
  if (!window.isSecureContext) {
    return new CameraError(
      "Camera needs a secure connection",
      "Browsers only allow camera access on https:// pages or on http://localhost. Open this app through https:// (see the deployment guide) or on the computer that runs it.",
      "InsecureContext",
    );
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return new CameraError("This browser can't use a camera", "Use a recent version of Chrome, Edge, Firefox or Safari.", "Unsupported");
  }
  return null;
}

export function describeError(err) {
  if (err instanceof CameraError) return err;
  switch (err && err.name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return new CameraError(
        "Camera access is blocked",
        "Allow the camera for this site (click the camera or lock icon in the address bar, set Camera to Allow), then press Start again.",
        err.name,
      );
    case "NotFoundError":
    case "DevicesNotFoundError":
      return new CameraError("No camera found", "Connect a camera, or check that it is enabled in your system settings.", err.name);
    case "NotReadableError":
    case "TrackStartError":
      return new CameraError("The camera is busy", "Another app or browser tab is using it. Close that app and try again.", err.name);
    case "OverconstrainedError":
      return new CameraError("This camera can't use that setting", "Pick a lower resolution or a different camera.", err.name);
    case "SecurityError":
      return new CameraError("Camera blocked by the browser", "Camera access is disabled for this page by a browser or system policy.", err.name);
    case "AbortError":
      return new CameraError("The camera didn't start", "Try again. If it keeps happening, restart the browser.", err.name);
    case "NotSupportedError":
      // e.g. embedded / headless browsers with no permission prompt, or camera disabled by policy
      return new CameraError(
        "This browser can't ask for camera access here",
        "Open the app in a regular Chrome, Edge, Firefox or Safari window and allow the camera when asked.",
        err.name,
      );
    default:
      return new CameraError("The camera didn't start", (err && err.message) || "Unknown error.", err && err.name);
  }
}

export class Camera {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.onEnded = null;
  }

  get active() {
    return !!this.stream && this.stream.getVideoTracks().some((t) => t.readyState === "live");
  }

  async listDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    const all = await navigator.mediaDevices.enumerateDevices();
    return all.filter((d) => d.kind === "videoinput");
  }

  /** choice: "" (default) | "facing:user" | "facing:environment" | a deviceId */
  async start(choice, resolution) {
    const unsupported = cameraSupport();
    if (unsupported) throw unsupported;
    const res = RESOLUTIONS[resolution] || RESOLUTIONS["1280x720"];
    const video = { width: { ideal: res.width }, height: { ideal: res.height }, frameRate: { ideal: 30, max: 30 } };
    if (choice && choice.startsWith("facing:")) video.facingMode = { ideal: choice.slice(7) };
    else if (choice) video.deviceId = { exact: choice };

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (err) {
      throw describeError(err);
    }
    this.stop();
    this.stream = stream;
    const track = stream.getVideoTracks()[0];
    track.addEventListener("ended", () => {
      // unplugged, revoked permission, or the OS took the camera away
      if (this.stream === stream && this.onEnded) this.onEnded();
    });
    this.video.srcObject = stream;
    this.video.muted = true;
    this.video.playsInline = true;
    try {
      await this.video.play();
    } catch (err) {
      this.stop();
      throw describeError(err);
    }
    if (!this.video.videoWidth) {
      await new Promise((r) => this.video.addEventListener("loadedmetadata", r, { once: true }));
    }
    return { settings: track.getSettings(), label: track.label };
  }

  stop() {
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  get frameRate() {
    const t = this.stream?.getVideoTracks()[0];
    return t ? t.getSettings().frameRate || 0 : 0;
  }
}

/** Copy the current video frame into a JPEG no wider than maxWidth (what the AI needs). */
export class FrameGrabber {
  constructor(maxWidth = 640, quality = 0.72) {
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d", { alpha: false });
    this.maxWidth = maxWidth;
    this.quality = quality;
  }

  grab(video) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return Promise.resolve(null);
    const scale = Math.min(1, this.maxWidth / vw);
    const w = Math.round(vw * scale);
    const h = Math.round(vh * scale);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.ctx.drawImage(video, 0, 0, w, h);
    return new Promise((resolve) => this.canvas.toBlob(resolve, "image/jpeg", this.quality));
  }
}
