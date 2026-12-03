// Landing page: show whether the AI model on this server is ready (real status, no login needed).
import { api } from "./api.js";
import { setStatus } from "./ui.js";

const pill = document.getElementById("st-model");
const TONES = { ready: ["ok", "Ready"], degraded: ["warn", "Fallback"], loading: ["busy", "Loading"], failed: ["error", "Failed"] };

async function check(attempt = 0) {
  try {
    const h = await api("/api/health");
    const [tone, label] = TONES[h.detector] || ["idle", "Unknown"];
    setStatus(pill, tone, label);
    if (h.detector === "loading" && attempt < 20) setTimeout(() => check(attempt + 1), 3000);
  } catch {
    setStatus(pill, "error", "Offline");
  }
}

check();
