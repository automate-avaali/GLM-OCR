# Deployment

The workflow is: **develop locally → push to GitHub → pull a tag on the server.**
Nothing is edited directly on the server. That way every deployed state has a
commit behind it and a rollback is one `git checkout` away.

```
Local machine                GitHub                 Windows Server
─────────────                ──────                 ──────────────
code, test, commit  ──push──►  main   ──git pull──►  D:\GLM-OCR
                               tags                  venv + weights
                                                     NSSM service :8081
```

Two things deliberately never travel through git:

| | Where it lives | Why |
| --- | --- | --- |
| **Weights** (~2 GB) | `D:\AI\Models\GLM-OCR` | Keeps clones fast; a model upgrade becomes a config change |
| **`.env`** | Server only, gitignored | Holds the API keys and machine-specific paths |

---

## Part 1 — Local machine (one time)

### 1. Push this repository

```powershell
cd D:\GLM-OCR
git init
git branch -M main
git add .
git commit -m "GLM-OCR FastAPI service: initial deployment"
git remote add origin https://github.com/<org>/glm-ocr-server.git
git push -u origin main
```

Before the first push, confirm nothing large slipped in:

```powershell
git ls-files | ForEach-Object { Get-Item $_ } |
  Sort-Object Length -Descending | Select-Object -First 10 Name, Length
```

Nothing should be more than a few hundred KB. If you see `.safetensors`, the
`.gitignore` was bypassed — remove it from the index before pushing.

### 2. Install and test locally

```powershell
.\scripts\install.ps1 -Dev
.\venv\Scripts\python.exe -m pytest
```

The suite needs no weights. To exercise the real model locally, follow steps 3–4
of Part 2 — it works the same on a laptop, just slower.

---

## Part 2 — Windows Server (one time)

Everything below runs in PowerShell on the server. You already have the folders
and a virtual environment; `install.ps1` reuses an existing `venv` rather than
replacing it.

### 1. Clone

```powershell
cd D:\
git clone https://github.com/<org>/glm-ocr-server.git GLM-OCR
cd D:\GLM-OCR
```

If you would rather keep the folders you already made, clone into a temporary
directory and copy the contents in — but a clean clone is less error-prone.

### 2. Install dependencies

```powershell
.\scripts\install.ps1
```

If unsigned scripts are blocked, use the wrapper instead: `.\scripts\install.bat`

The script picks Python 3.11 or 3.12 via the `py` launcher when available.
To force a specific interpreter:

```powershell
.\scripts\install.ps1 -Python "C:\Program Files\Python311\python.exe"
```

### 3. Configure

```powershell
notepad .env
```

At minimum:

```ini
GLMOCR_MODEL_PATH=D:/AI/Models/GLM-OCR
GLMOCR_HF_HOME=D:/AI/Models/hf-cache
GLMOCR_PORT=8081
GLMOCR_API_KEYS=<paste a generated key>
```

Use forward slashes in paths. Generate a key with:

```powershell
.\venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 4. Download the weights

```powershell
.\venv\Scripts\python.exe scripts\download_model.py
```

About 2 GB, resumable, and only needed once per machine. To pin an exact version
for reproducibility, pass the commit sha:

```powershell
.\venv\Scripts\python.exe scripts\download_model.py --revision <sha>
```

### 5. Verify the model before involving HTTP

```powershell
.\venv\Scripts\python.exe scripts\smoke_test.py
```

This loads the weights and OCRs a generated page, printing parameter count,
resolved dtype, thread count and tokens/second. If it fails here, the problem is
the environment or the weights — not the API.

### 6. Run in the foreground once

```powershell
.\scripts\run_api.ps1
```

From another shell:

```powershell
curl.exe http://localhost:8081/health
curl.exe http://localhost:8081/health/ready
curl.exe http://localhost:8081/v1/info
```

`/health/ready` returns 503 until the weights are resident. Stop with Ctrl+C
once all three answer.

### 7. Install as a Windows service

A console process dies with the RDP session, so run it under
[NSSM](https://nssm.cc/download). Unzip `nssm.exe` somewhere on `PATH`, then from
an **elevated** prompt:

```powershell
.\scripts\install_service.ps1 -OpenFirewall
```

That registers the service with automatic start, restart-on-crash and log
rotation, and opens the port for the Domain and Private firewall profiles.

```powershell
Get-Service GLM-OCR
Restart-Service GLM-OCR
Get-Content logs\glm-ocr.log -Tail 50 -Wait
```

To remove it: `.\scripts\install_service.ps1 -Remove`

---

## Part 3 — Deploying a change

On the local machine:

```powershell
git checkout -b feature/whatever
# edit, test
.\venv\Scripts\python.exe -m pytest
git commit -am "..."
git push -u origin feature/whatever
# open a PR, merge to main, then tag the release
git checkout main; git pull
git tag -a v1.1.0 -m "Release 1.1.0"
git push origin v1.1.0
```

On the server:

```powershell
cd D:\GLM-OCR
git fetch --all --tags
git checkout v1.1.0
.\scripts\install.ps1          # only reinstalls if requirements changed
Restart-Service GLM-OCR
curl.exe http://localhost:8081/health/ready
```

Deploying tags rather than `main` means the server is always on a named version,
and rolling back is `git checkout v1.0.0; Restart-Service GLM-OCR`.

`.env` and the weights are untouched by any of this.

---

## Upgrading the model

No code change is needed:

```powershell
.\venv\Scripts\python.exe scripts\download_model.py --repo zai-org/GLM-OCR-v2 --target D:/AI/Models/GLM-OCR-v2
# point GLMOCR_MODEL_PATH at the new directory in .env
Restart-Service GLM-OCR
curl.exe http://localhost:8081/v1/info    # confirm the new source and parameter count
```

Keep the old directory until the new one is proven — reverting is one `.env` edit
and a restart.

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `/health/ready` stays 503 | Read the `detail` field, then `logs\glm-ocr.log`. Usually `GLMOCR_MODEL_PATH` points somewhere empty. |
| `GLMOCR_MODEL_PATH points at ... which does not exist` | Run `scripts\download_model.py`, or fix the path. This is raised deliberately rather than silently downloading 2 GB. |
| `neither GlmOcrForConditionalGeneration nor AutoModelForImageTextToText` | transformers is too old: `.\venv\Scripts\python.exe -m pip install -U "transformers>=5.3"` |
| Service will not start, nothing in `glm-ocr.log` | The failure is before logging is configured. Check `logs\service-stderr.log`. |
| Very slow pages | Lower `GLMOCR_MAX_IMAGE_SIDE` to 2048 and `GLMOCR_PDF_RENDER_DPI` to 150. Confirm `torch_threads` in `/v1/info` matches the core count. |
| Requests queue up | Expected — one inference uses every core. `GLMOCR_MAX_CONCURRENCY` above 1 makes each request slower, not the batch faster. |
| Memory grows over a long run | Cap `GLMOCR_MAX_NEW_TOKENS`; a runaway generation on a noisy scan is the usual cause. The inference deadline also bounds it. |
| 401 / 403 on `/v1/*` | Missing or wrong `X-API-Key`. `GET /v1/info` reports whether auth is on. |
| Port already in use | `Get-NetTCPConnection -LocalPort 8081` to find the owner, or change `GLMOCR_PORT`. |

### Health check from another machine

```powershell
Invoke-RestMethod http://<server>:8081/health
```

No answer while localhost works means the firewall rule is missing — re-run
`install_service.ps1 -OpenFirewall`.
