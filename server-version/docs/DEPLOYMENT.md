# Deployment guide

Pick the setup that matches how you will use the counter:

| Setup | Camera on | AI runs on | HTTPS | Section |
|-------|-----------|-----------|-------|---------|
| Laptop / desktop with webcam | same computer | same computer | not needed (`localhost`) | [A](#a-your-own-computer-default) |
| Phone or tablet as the camera | phone | a computer on the same Wi-Fi | **required** | [B](#b-phones-and-other-devices-on-your-wi-fi-https) |
| Public URL, any device | any device | cloud server | **required** (automatic with Caddy) | [C](#c-cloud-server--vps-behind-caddy-or-nginx) |
| Container platform | any device | container | from the platform | [D](#d-docker-render-railway-flyio-any-docker-host) |

**Privacy note:** camera frames are processed wherever the backend runs. With A and B the
video never leaves your network. With C and D frames travel (encrypted) to your server,
are analysed in memory and are discarded - still never stored. Choose A or B when you can.

**Why HTTPS?** Browsers only give web pages camera access on `https://` or on
`http://localhost`. Opening `http://192.168.1.20:8000` on a phone will **not** show a camera
prompt. This is a browser rule, not an app limitation.

---

## A. Your own computer (default)

Follow the README quick start. The default `.env` binds to `127.0.0.1:8000`: only this
computer can reach the app, no login is needed, and analytics go to `data/smartvision.db`.

```bash
python run.py        # open http://localhost:8000
```

To keep it running in the background on Linux/macOS use `nohup python run.py &` or the
systemd unit from section C.

## B. Phones and other devices on your Wi-Fi (HTTPS)

The computer runs the backend, and the phone opens the dashboard over HTTPS.

**1. Find the computer's LAN IP address**

* Windows: `ipconfig` and look for *IPv4 Address*, e.g. `192.168.1.20`
* macOS: `ipconfig getifaddr en0`
* Linux: `hostname -I`

**2. Create a certificate** (replace the IP address with yours). Pick one option.

*Option 1 - self-signed with OpenSSL* (OpenSSL comes with Git for Windows; use Git Bash):

```bash
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout certs/key.pem -out certs/cert.pem \
  -subj "/CN=smartvision.local" \
  -addext "subjectAltName=IP:192.168.1.20,DNS:localhost"
```

The phone shows a "connection not private" warning once. Choose *Advanced -> Proceed*.

*Option 2 - mkcert (trusted certificate, no warning).* Recommended for iPhones, because
Safari can refuse secure WebSocket connections to an untrusted certificate:

```bash
mkcert -install                       # creates a local certificate authority
mkcert -cert-file certs/cert.pem -key-file certs/key.pem 192.168.1.20 localhost
```

Then install mkcert's root certificate on the phone (`mkcert -CAROOT` shows where it is).
iOS: send `rootCA.pem` to the phone, install the profile, then enable it under
*Settings -> General -> About -> Certificate Trust Settings*.
Android: *Settings -> Security -> Encryption & credentials -> Install a certificate -> CA certificate*
(the exact menu path differs between phone makers; search Settings for "certificate").

`certs/` and `*.pem` are in `.gitignore`. Never commit keys.

**3. Edit `.env`**

```ini
ENVIRONMENT=production
HOST=0.0.0.0
PORT=8443
SSL_CERTFILE=certs/cert.pem
SSL_KEYFILE=certs/key.pem
ALLOWED_HOSTS=localhost,127.0.0.1,192.168.1.20
ALLOWED_ORIGINS=https://192.168.1.20:8443,https://localhost:8443
# python -c "import secrets; print(secrets.token_urlsafe(32))"
ACCESS_TOKEN=<paste a generated token>
# python -c "import secrets; print(secrets.token_hex(32))"
SECRET_KEY=<paste a different generated value>
```

`HOST=0.0.0.0` makes the app reachable from other devices, so the app **requires** an
`ACCESS_TOKEN` (it refuses to start without one). Everyone opening the dashboard must log in
with that token.

**4. Start and connect**

```bash
python run.py
```

* Allow Python through the firewall when asked (Windows: *Private networks*).
* On the phone open `https://192.168.1.20:8443/dashboard`, accept the certificate (option 1),
  log in with the token, press **Start counting**, allow the camera and pick the rear camera.

## C. Cloud server / VPS behind Caddy or nginx

Example for Ubuntu 22.04 / 24.04 with a domain `counter.example.com` pointing at the server.
Use a machine with at least 2 vCPUs and 2 GB RAM. YOLO26n needs about 40 ms per frame on 2
modern cores, and much longer on shared "burstable" CPUs.

**1. Install the app**

```bash
sudo apt update && sudo apt install -y python3-venv git
sudo useradd --system --create-home --home-dir /opt/smartvision smartvision
sudo -u smartvision git clone https://github.com/anantttt1/People-Count-PROJECT.git /opt/smartvision/app
cd /opt/smartvision/app
sudo -u smartvision python3 -m venv .venv
sudo -u smartvision .venv/bin/pip install -r requirements.txt
sudo -u smartvision cp .env.example .env
sudo chmod 600 .env
```

**2. `.env` for running behind a reverse proxy on the same machine**

```ini
ENVIRONMENT=production
HOST=127.0.0.1
PORT=8000
TRUST_PROXY=true
FORWARDED_ALLOW_IPS=127.0.0.1,::1
ALLOWED_HOSTS=counter.example.com
ALLOWED_ORIGINS=https://counter.example.com
ACCESS_TOKEN=<generated token>
SECRET_KEY=<different generated value>
STORAGE_BACKEND=supabase              # or keep sqlite (file in data/)
SUPABASE_URL=https://<project>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=sb_secret_...
```

`TRUST_PROXY=true` lets the app see the real client IP (for the login rate limit) and know
the original request was HTTPS. `FORWARDED_ALLOW_IPS` must list only the proxy's address.
`*` is refused, because clients could then fake their IP.

**3. systemd service** - `/etc/systemd/system/smartvision.service`:

```ini
[Unit]
Description=Smart Vision AI people counter
After=network-online.target
Wants=network-online.target

[Service]
User=smartvision
WorkingDirectory=/opt/smartvision/app
ExecStart=/opt/smartvision/app/.venv/bin/python run.py
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now smartvision
journalctl -u smartvision -f          # live log
```

**4a. Caddy (automatic HTTPS certificates)** - install Caddy, then `/etc/caddy/Caddyfile`:

```
counter.example.com {
    reverse_proxy 127.0.0.1:8000
}
```

`sudo systemctl reload caddy`. Caddy gets a Let's Encrypt certificate, forwards WebSockets
and sets `X-Forwarded-For` / `X-Forwarded-Proto` automatically.

**4b. nginx** (if you already use it; certificates via certbot):

```nginx
server {
    listen 443 ssl;
    server_name counter.example.com;
    # ssl_certificate / ssl_certificate_key lines added by certbot

    client_max_body_size 4m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;       # WebSocket
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 3600s;                     # long-lived /ws/stream
    }
}
```

Open `https://counter.example.com`, log in with the token and start counting.

## D. Docker (Render, Railway, Fly.io, any Docker host)

The repository has a `Dockerfile` (Python 3.12 slim, CPU onnxruntime, YOLO26n and YOLO11n
models downloaded at build time, unprivileged user). It was written for this project but has
**not been built in the development environment** (no Docker daemon there). If a build step
fails, the error message will point at the line to fix.

**Run locally:**

```bash
docker build -t smart-vision-ai .
docker run --rm -p 8000:8000 --env-file .env.docker smart-vision-ai
```

with a `.env.docker` such as:

```ini
ACCESS_TOKEN=<generated token>
ALLOWED_HOSTS=localhost,127.0.0.1
ALLOWED_ORIGINS=http://localhost:8000
```

The container listens on `0.0.0.0`, so `ACCESS_TOKEN` is required.

**On a platform** (Render "Web Service" with runtime *Docker*, Railway, Fly.io ...):

1. Create the service from the GitHub repository. The platform finds the `Dockerfile`.
2. Set environment variables in the platform dashboard (not in a committed file):
   ```ini
   ENVIRONMENT=production
   TRUST_PROXY=true
   FORWARDED_ALLOW_IPS=<the platform's proxy network, e.g. 10.0.0.0/8 - check its docs>
   ALLOWED_HOSTS=<your-app>.onrender.com
   ALLOWED_ORIGINS=https://<your-app>.onrender.com
   ACCESS_TOKEN=<generated token>
   SECRET_KEY=<different generated value>
   STORAGE_BACKEND=supabase
   SUPABASE_URL=https://<project>.supabase.co
   SUPABASE_SERVICE_ROLE_KEY=sb_secret_...
   ```
   Most platforms set `PORT` themselves, and `run.py` reads it.
3. Health check path: `/api/health`. If the platform's checker gets **400 Host not allowed**,
   add the host name it uses to `ALLOWED_HOSTS`, or use a TCP check instead.
4. Use **Supabase**. Container disks are wiped on redeploy, so a SQLite file would lose the
   analytics.

Free tiers with a fraction of a CPU will run detection at only a few frames per second.
Counting still works, but fast walkers may be tracked less reliably (see HOW_IT_WORKS,
limitations).

---

## Supabase setup (detailed)

1. Create a project at [supabase.com](https://supabase.com). Choose a region close to the server.
   Keep the **Data API** enabled.
2. **SQL Editor -> New query** -> paste all of `database/schema.sql` -> **Run**.
   It creates 4 tables, indexes and Row Level Security, and is safe to run again.
   It also contains explicit `grant ... to service_role` lines. Since 2026 Supabase no longer
   gives new tables to API roles automatically (new projects from 30 May 2026, existing
   projects from 30 October 2026), so without those grants every write fails with
   *permission denied*.
3. **Project Settings -> API Keys**: copy the **Project URL** and a **secret key**
   (`sb_secret_...`). The legacy `service_role` key also works, but Supabase is phasing the
   legacy keys out.
4. Put them in `.env` (or the platform's environment settings):
   ```ini
   STORAGE_BACKEND=supabase
   SUPABASE_URL=https://<project>.supabase.co
   SUPABASE_SERVICE_ROLE_KEY=sb_secret_...
   ```
5. Restart the app. The dashboard header shows **Database: Supabase**, and after a counting
   session rows appear in **Table Editor -> sessions / events**.

Security model: RLS is enabled on every table with **no policies** for `anon` /
`authenticated`, and the schema revokes their table privileges. The publishable/anon key
can't read or write anything even if it leaks. The secret key bypasses RLS and lives only on
the server. The app refuses to start if a publishable/anon key is put in
`SUPABASE_SERVICE_ROLE_KEY`.

## Production checklist

- [ ] `ENVIRONMENT=production` (the app then insists on HTTPS, `ACCESS_TOKEN` and `SECRET_KEY`)
- [ ] `ACCESS_TOKEN` and `SECRET_KEY` generated with `secrets`, different from each other, stored only in `.env` / platform settings
- [ ] `ALLOWED_HOSTS` and `ALLOWED_ORIGINS` list exactly your domain(s)
- [ ] HTTPS in front (Caddy / nginx / platform), `TRUST_PROXY=true` with a narrow `FORWARDED_ALLOW_IPS`
- [ ] Supabase: latest `schema.sql` run, secret key only on the server, RLS shows *enabled* on all 4 tables
- [ ] `.env` is not in git (`git status` must not list it)
- [ ] Optional: pin the model with `YOLO_MODEL_SHA256` (`sha256sum models/yolo26n.onnx`)
- [ ] Test one counting session end to end and compare it with a manual count

## GPU acceleration (optional)

* **NVIDIA + ONNX (default model format):** `pip uninstall onnxruntime && pip install onnxruntime-gpu`,
  then `YOLO_DEVICE=cuda`. The CUDA / cuDNN versions must match that onnxruntime-gpu release
  (see the onnxruntime docs). If the CUDA provider is missing, the log says so and the app uses the CPU.
  The dashboard shows the device in use next to the model name.
* **PyTorch / Apple Silicon:** `pip install -r requirements-ultralytics.txt`, then
  `YOLO_MODEL=yolo26n.pt` and `YOLO_DEVICE=cuda` or `mps`.
* A GPU makes `yolo26s.onnx` (more accurate) practical in real time.

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `Configuration error: ...` at start | The message says which setting is unsafe or missing. Fix `.env` and start again |
| Phone shows no camera prompt | Page is not HTTPS. Use section B or C |
| `{"detail":"Host not allowed"}` | Add the host name / IP you typed in the address bar to `ALLOWED_HOSTS` |
| `Cross-site request blocked` / WebSocket closes at once | Add the exact origin (`https://host:port`) to `ALLOWED_ORIGINS`. The server log shows `WebSocket rejected: origin ... host ...` |
| Dashboard asks for login on every restart (development) | Set `SECRET_KEY` in `.env` so cookies stay valid |
| AI model status *Degraded* / HOG warning | YOLO failed to load or download. See the log. Put `yolo26n.onnx` in `models/` and set `ALLOW_MODEL_DOWNLOAD=false` |
| Database status *Error* with Supabase, log says `permission denied for table` | Run the latest `database/schema.sql` again (it has the grants) |
| Supabase `HTTP 401` in the log | Wrong key or URL. Copy the secret key again |
| Low detection FPS | Use `yolo26n`, lower the camera resolution, close other heavy programs, or use a GPU |
