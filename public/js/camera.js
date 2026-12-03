// Camera access. The browser always asks the person for permission; nothing starts secretly,
// and no frame ever leaves the page.

export class CameraError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

/** Turns a getUserMedia failure into a short title and a "what to do" hint. */
export function describeCameraError(err) {
  const name = (err && err.name) || '';
  if (err instanceof CameraError && err.code === 'insecure') {
    return { code: 'insecure', title: 'Camera needs a secure page', hint: 'Open this app over https:// (or http://localhost). Browsers block cameras on plain http pages.' };
  }
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
    return { code: 'denied', title: 'Camera access is blocked', hint: 'Tap the camera or lock icon next to the address bar, set Camera to Allow, then press Try again.' };
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError' || name === 'OverconstrainedError') {
    return { code: 'none', title: 'No camera found', hint: 'Connect a camera (or turn it on), then press Try again.' };
  }
  if (name === 'NotSupportedError' || name === 'TypeError') {
    return { code: 'unsupported', title: 'Camera not supported here', hint: 'Open this app in an up-to-date Chrome, Edge, Safari or Firefox, over https.' };
  }
  if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') {
    return { code: 'busy', title: 'The camera is busy', hint: 'Another app or browser tab is using it. Close that, then press Try again.' };
  }
  return { code: 'unknown', title: 'Could not start the camera', hint: (err && err.message) || 'Press Try again.' };
}

const REAR = /back|rear|environment/i;

export class Camera {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.deviceId = null;
    this.facing = '';
    this.label = '';
    this.onended = null;
  }

  async start({ deviceId } = {}) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new CameraError('insecure', 'Camera API unavailable');
    }
    this.stop();
    const base = { width: { ideal: 1280 }, height: { ideal: 720 } };
    const attempts = [
      deviceId ? { ...base, deviceId: { exact: deviceId } } : { ...base, facingMode: { ideal: 'environment' } },
      base,
      true,
    ];
    let stream = null;
    let lastErr = null;
    for (const video of attempts) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
        break;
      } catch (err) {
        lastErr = err;
        if (err && (err.name === 'NotAllowedError' || err.name === 'SecurityError' || err.name === 'NotReadableError')) throw err;
      }
    }
    if (!stream) throw lastErr;

    this.stream = stream;
    const track = stream.getVideoTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    this.deviceId = settings.deviceId || deviceId || null;
    this.facing = settings.facingMode || '';
    this.label = track.label || '';
    track.addEventListener('ended', () => { if (this.stream === stream && this.onended) this.onended(); });

    const v = this.video;
    v.muted = true;
    v.playsInline = true;
    v.srcObject = stream;
    await v.play().catch(() => {});
    if (!v.videoWidth) {
      await new Promise((resolve) => {
        const done = () => { v.removeEventListener('loadedmetadata', done); resolve(); };
        v.addEventListener('loadedmetadata', done);
        setTimeout(done, 3000);
      });
    }
    const devices = await this.listDevices();
    return { width: v.videoWidth, height: v.videoHeight, deviceCount: devices.length };
  }

  async listDevices() {
    try {
      return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    } catch {
      return [];
    }
  }

  /** Switch to the next camera (front/back/another webcam). */
  async next() {
    const devices = await this.listDevices();
    if (devices.length < 2) return null;
    const i = devices.findIndex((d) => d.deviceId === this.deviceId);
    return this.start({ deviceId: devices[(i + 1) % devices.length].deviceId });
  }

  /** Front cameras and laptop webcams look natural mirrored; rear cameras do not. */
  get shouldMirror() {
    return !(this.facing === 'environment' || REAR.test(this.label));
  }

  stop() {
    const s = this.stream;
    this.stream = null;
    if (s) s.getTracks().forEach((t) => t.stop());
    this.video.srcObject = null;
  }
}
