// WebSocket client for /ws/stream. Emits one DOM event per server message type
// ("ready", "session", "result", "error", "stopped", ...), plus "open" and "close".

export class LiveSocket extends EventTarget {
  constructor() {
    super();
    this.ws = null;
  }

  get open() {
    return this.ws && this.ws.readyState === WebSocket.OPEN;
  }

  connect(timeoutMs = 8000) {
    this.close();
    const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/stream`;
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    return new Promise((resolve, reject) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          ws.close();
          reject(new Error("The server didn't answer in time."));
        }
      }, timeoutMs);
      ws.onmessage = (e) => {
        let msg;
        try {
          msg = JSON.parse(e.data);
        } catch {
          return;
        }
        if (!settled && (msg.type === "ready" || msg.type === "error")) {
          settled = true;
          clearTimeout(timer);
          if (msg.type === "ready") resolve(msg);
          else reject(Object.assign(new Error(msg.message), { code: msg.code }));
        }
        this.dispatchEvent(new CustomEvent(msg.type, { detail: msg }));
      };
      ws.onopen = () => this.dispatchEvent(new Event("open"));
      ws.onclose = (e) => {
        clearTimeout(timer);
        if (!settled) {
          settled = true;
          reject(Object.assign(new Error(e.code === 4401 ? "Login required" : "Connection to the server failed."), { code: e.code }));
        }
        if (this.ws === ws) this.ws = null;
        this.dispatchEvent(new CustomEvent("close", { detail: { code: e.code, reason: e.reason } }));
      };
    });
  }

  send(obj) {
    if (this.open) this.ws.send(JSON.stringify(obj));
  }

  sendFrame(buffer) {
    if (!this.open) return false;
    this.ws.send(buffer);
    return true;
  }

  close() {
    if (this.ws) {
      const ws = this.ws;
      this.ws = null;
      ws.onclose = null;
      ws.onmessage = null;
      ws.close(1000);
    }
  }
}
