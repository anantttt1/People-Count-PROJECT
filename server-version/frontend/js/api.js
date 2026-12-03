// REST client + the access-token login flow shared by the dashboard and analytics pages.
// The token is sent once to /api/auth/login; the server answers with an HttpOnly cookie,
// so nothing secret is ever stored in JavaScript or localStorage.

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function messageFrom(data, fallback) {
  if (!data) return fallback;
  const d = data.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d) && d.length) {
    const first = d[0];
    const where = (first.loc || []).filter((p) => p !== "body" && p !== "query").join(".");
    return where ? `${where}: ${first.msg}` : first.msg;
  }
  return fallback;
}

export async function api(path, { method = "GET", body, signal } = {}) {
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      credentials: "same-origin",
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new ApiError(0, "The server can't be reached. Check that it is running.");
  }
  const type = res.headers.get("content-type") || "";
  const data = type.includes("application/json") ? await res.json().catch(() => null) : null;
  if (res.status === 401 && !path.startsWith("/api/auth/")) {
    document.dispatchEvent(new CustomEvent("auth-required"));
  }
  if (!res.ok) throw new ApiError(res.status, messageFrom(data, `Request failed (${res.status})`));
  return data;
}

export const timeZone = () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";

// ------------------------------------------------------------------ login gate
let gate = null;

function loginDialog() {
  const dlg = document.getElementById("login-dialog");
  const form = dlg.querySelector("form");
  const input = dlg.querySelector("input[name=token]");
  const error = dlg.querySelector(".form-error");
  const submit = dlg.querySelector("button[type=submit]");
  return { dlg, form, input, error, submit };
}

/** Resolves once the user may call the API (immediately when auth is off). */
export async function ensureAuth() {
  const status = await api("/api/auth/status");
  const logout = document.getElementById("logout");
  if (logout) logout.hidden = !status.auth_enabled;
  if (!status.auth_enabled || status.authenticated) return status;
  return promptLogin();
}

export function promptLogin() {
  if (gate) return gate;
  const { dlg, form, input, error, submit } = loginDialog();
  gate = new Promise((resolve) => {
    error.textContent = "";
    dlg.addEventListener("cancel", (e) => e.preventDefault()); // the page is useless without login
    form.onsubmit = async (e) => {
      e.preventDefault();
      submit.disabled = true;
      error.textContent = "";
      try {
        await api("/api/auth/login", { method: "POST", body: { token: input.value } });
        input.value = "";
        dlg.close();
        gate = null;
        resolve({ auth_enabled: true, authenticated: true });
      } catch (err) {
        error.textContent = err.status === 401 ? "That access token is not correct." : err.message;
        input.select();
      } finally {
        submit.disabled = false;
      }
    };
    dlg.showModal();
    input.focus();
  });
  return gate;
}

export function wireLogout() {
  const btn = document.getElementById("logout");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    await api("/api/auth/logout", { method: "POST" }).catch(() => {});
    location.reload();
  });
}
