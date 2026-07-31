# GLM-OCR Service

A CPU-only REST API around [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) —
a document OCR model (CogViT vision encoder + a GLM-0.5B decoder) that scores
94.62 on OmniDocBench V1.5. The model card advertises 0.9B parameters; the count
measured at load is 1,107.4M.

At that size it runs on an ordinary Xeon with no GPU — roughly 3.6 GB resident
in float32.

> **Latency, measured:** a real 1700×2200 invoice page takes **~194 seconds**
> (4,828 vision tokens in, 115 out). A smaller 1000×620 page takes ~25 s. Cost
> is dominated by image *area*, not text volume. This is not a service you call
> synchronously from a UI — queue the work. See
> [Performance on CPU](#performance-on-cpu).

```
Client
  │  HTTP  (multipart or JSON)
  ▼
FastAPI  :8081          app/api
  │
  ▼
OCR service             app/services   ← prompt building, concurrency gate
  │
  ▼
Transformers            app/models     ← GlmOcrForConditionalGeneration
  │
  ▼
PyTorch (CPU)
  │
  ▼
Intel Xeon
```

Weights are **not** in this repository. They live outside it (default
`D:/AI/Models/GLM-OCR`) and are located through configuration, so upgrading the
model never touches application code.

---

## Quick start

```powershell
git clone <your-repo-url> D:\GLM-OCR
cd D:\GLM-OCR

.\scripts\install.ps1                                  # venv + dependencies
notepad .env                                           # set GLMOCR_MODEL_PATH
.\venv\Scripts\python.exe scripts\download_model.py    # ~2 GB, once per machine
.\venv\Scripts\python.exe scripts\smoke_test.py        # model works?
.\scripts\run_api.ps1                                  # serve
```

Then open <http://localhost:8081/docs>.

On Linux, use the shell equivalents:

```bash
chmod +x scripts/*.sh
./scripts/install.sh                      # auto-detects GPU vs CPU
./venv/bin/python scripts/download_model.py
./venv/bin/python scripts/smoke_test.py
./scripts/run_api.sh
```

Full server instructions:

- **Windows / CPU** — [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) (NSSM service, firewall)
- **Linux / GPU** — [docs/DEPLOY-GPU.md](docs/DEPLOY-GPU.md) (systemd, CUDA, tuning)

One codebase serves both. The difference is `GLMOCR_DEVICE`, the dtype, and which
requirements file you install — no forked branches.

---

## API

Interactive docs at `/docs`. Set `X-API-Key` on every `/v1/*` call once
`GLMOCR_API_KEYS` is configured; `/health*` always stays open.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/ocr` | OCR an image or PDF (multipart) |
| `POST` | `/v1/ocr/base64` | OCR a base64 image (JSON) |
| `POST` | `/v1/extract` | Fill a JSON skeleton from an image or one PDF page |
| `POST` | `/v1/extract/base64` | Same, base64 input |
| `GET` | `/health` | Liveness — answers before the model is loaded |
| `GET` | `/health/ready` | Readiness — 503 until the weights are resident |
| `GET` | `/v1/info` | Model, limits and runtime configuration |

### Tasks

`task` selects the prompt the model was trained on:

| `task` | Prompt sent to the model | Output |
| --- | --- | --- |
| `text` (default) | `Text Recognition:` | Full page as text/markdown |
| `formula` | `Formula Recognition:` | LaTeX |
| `table` | `Table Recognition:` | Structured table markup |
| — | your `schema` | JSON, via `/v1/extract` |

### Examples

OCR a scanned page:

```powershell
curl.exe -X POST http://localhost:8081/v1/ocr `
  -H "X-API-Key: $env:GLMOCR_KEY" `
  -F "file=@samples/invoice.png" `
  -F "task=text"
```

Selected pages of a PDF:

```powershell
curl.exe -X POST http://localhost:8081/v1/ocr `
  -F "file=@samples/contract.pdf" -F "pages=1,4-6"
```

Pull named fields out of a document. Accepts an image or a PDF; `page` selects
which PDF page (default 1, one page per call):

```powershell
curl.exe -X POST http://localhost:8081/v1/extract `
  -F "file=@samples/invoice.pdf" -F "page=1" `
  -F 'schema={"invoice_no":"","invoice_date":"","vendor":{"name":"","gstin":""},"total":""}'
```

```json
{
  "request_id": "9f2c1a7b4e05",
  "data": {
    "invoice_no": "INV-2026-0042",
    "invoice_date": "30-07-2026",
    "vendor": { "name": "Avaali Solutions", "gstin": "29AABCU9603R1ZM" },
    "total": "155000.00"
  },
  "raw_text": "{ ... }",
  "parse_error": null,
  "completion_tokens": 96,
  "seconds": 11.4
}
```

`data` is `null` when the model's output will not parse as JSON — the OCR still
succeeded, so `raw_text` is always populated. Check `parse_error` for the reason.

Every response carries `X-Request-ID`; the same id appears in `logs/glm-ocr.log`,
which is how you trace one slow request through the log.

---

## Configuration

Layered, highest priority first:

1. Environment variables — `GLMOCR_PORT=9000`
2. `.env` in the repo root (**not committed**)
3. `config/settings.json` (**committed** — shared defaults)
4. Defaults in [app/core/config.py](app/core/config.py)

Copy [.env.example](.env.example) to `.env` on each machine. The keys that
matter most:

| Key | Default | Notes |
| --- | --- | --- |
| `GLMOCR_MODEL_PATH` | `zai-org/GLM-OCR` | A local directory, or a repo id to download on first use |
| `GLMOCR_PORT` | `8081` | |
| `GLMOCR_API_KEYS` | *(empty)* | Comma-separated. Empty disables auth |
| `GLMOCR_DEVICE` | `auto` | `auto` \| `cuda` \| `cpu`. **Pin `cuda` on a GPU host** — `auto` silently falls back to CPU, which is ~25× slower |
| `GLMOCR_TORCH_DTYPE` | `auto` | bfloat16 on GPU, float32 on CPU |
| `GLMOCR_TORCH_NUM_THREADS` | `0` | CPU only. `0` = every core |
| `GLMOCR_MAX_IMAGE_SIDE` | `3072` | **The main latency lever** — vision tokens scale with area |
| `GLMOCR_MAX_CONCURRENCY` | `1` | CPU: keep at 1, requests queue rather than fight for cores. **GPU: 2–4 is a real throughput win** |
| `GLMOCR_PDF_RENDER_DPI` | `200` | 150 is faster; 300 only for small print |
| `GLMOCR_PRELOAD_MODEL` | `true` | Load at startup instead of on first request |

---

## Performance on CPU

Two measured points, float32 on 8 threads:

| Input | Prompt tokens | Output tokens | Seconds |
| --- | --- | --- | --- |
| Generated page, 1000×620 | 804 | 91 | 25.4 |
| Real invoice, 1700×2200 | 4,828 | 115 | 193.7 |

Six times the vision tokens cost roughly eight times the time, while output
tokens barely moved — the expense is **processing the image, not generating the
text**.

One inference already uses every core, so the levers are input size and token
count, not parallelism:

- **`max_image_side`** — halving the longest edge cuts vision tokens roughly
  fourfold. Try 2048 before accepting slow pages.
- **`pdf_render_dpi`** — 200 suits normal print; 150 is noticeably faster.
- **`max_new_tokens`** — a dense page needs a few thousand; a receipt needs a few
  hundred. Lower it per request when you know the document.
- **`task`** — `table` and `formula` on a page that is mostly prose wastes tokens.

`GET /v1/info` reports the resolved dtype, thread count and load time, which is
the fastest way to confirm the box is configured as you intended.

---

## Repository layout

```
app/
  main.py            FastAPI factory, middleware, error handlers, lifespan
  api/               routes_ocr.py, routes_health.py
  core/              config.py, logging.py, security.py
  models/loader.py   weight loading, thread config, singleton lifecycle
  services/          ocr_service.py (inference), pdf_service.py (rasterising)
  schemas/           request/response contracts
  utils/             image decoding, upload limits
config/settings.json committed defaults
requirements/        base.txt, windows-cpu.txt, dev.txt
scripts/             install, run, download_model, smoke_test, install_service
tests/               runs without weights — inference is stubbed
docs/DEPLOYMENT.md   server procedure
```

---

## Development

```powershell
.\scripts\install.ps1 -Dev
.\venv\Scripts\python.exe -m pytest        # no weights needed
.\venv\Scripts\python.exe -m ruff check .
.\scripts\run_api.ps1 -Reload
```

The test suite stubs inference and sets `GLMOCR_PRELOAD_MODEL=false`, so it runs
in seconds without downloading anything.

Branch off `main`, open a pull request, and deploy by pulling a tag on the
server — see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Licensing

The GLM-OCR weights are MIT-licensed. This service code is separate from the
model; note that the upstream full pipeline also ships PP-DocLayoutV3 under
Apache 2.0, which this deployment does **not** use — layout analysis is left to
the model itself.
