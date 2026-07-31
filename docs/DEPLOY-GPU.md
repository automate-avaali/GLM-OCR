# Deploying on a Linux GPU host

The same repository runs on both targets. Nothing forks — the difference is two
settings and which requirements file you install.

|  | Windows Server (existing) | Linux + GPU (this guide) |
| --- | --- | --- |
| Device | CPU, 8 threads | NVIDIA GPU |
| Precision | float32 | bfloat16 |
| Requirements | `requirements/windows-cpu.txt` | `requirements/linux-gpu.txt` |
| Install | `scripts/install.ps1` | `scripts/install.sh` |
| Run | `scripts/run_api.ps1` | `scripts/run_api.sh` |
| Service | NSSM | systemd (`deploy/glm-ocr.service`) |
| Measured | **193 s** per 1700×2200 page | expect **single-digit seconds** |

The model is ~1.1B parameters — about 2.2 GB in bfloat16. That fits any modern
GPU with room to spare, so the CPU bottleneck disappears entirely.

---

## 1. Confirm the GPU

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
```

Note `memory.total`. In bfloat16 the weights need ~2.2 GB, plus a few hundred MB
for activations per concurrent request — so almost anything works, including a
card already shared with another workload.

## 2. Clone and install

```bash
sudo apt-get update && sudo apt-get install -y python3-venv git
git clone https://github.com/automate-avaali/GLM-OCR.git
cd GLM-OCR
chmod +x scripts/*.sh
./scripts/install.sh
```

`install.sh` detects the GPU via `nvidia-smi` and installs
`requirements/linux-gpu.txt`. Force it either way with `--gpu` / `--cpu`.

On Linux the default PyPI torch wheel **already bundles CUDA** — the opposite of
Windows, where PyPI ships the CPU build. So no index override is needed; it just
means a ~2.5 GB download.

The script finishes by printing what actually resolved:

```
  torch        2.x.x
  cuda build   12.x
  cuda usable  True
  gpu          NVIDIA L4, 22.5 GiB, sm_89
```

**`cuda usable` must say `True`.** If it says `False`, torch cannot see the GPU
and everything below will silently run on the CPU.

## 3. Configure

```bash
nano .env
```

```ini
GLMOCR_MODEL_PATH=/opt/models/GLM-OCR
GLMOCR_HF_HOME=/opt/models/hf-cache

# Require the GPU. Do NOT leave this as "auto" on a GPU host: auto falls back to
# CPU on a driver or torch problem, and a ~25x slowdown is easy to miss.
GLMOCR_DEVICE=cuda

# auto = bfloat16 on GPU. Leave it.
GLMOCR_TORCH_DTYPE=auto

# A 1.1B model leaves a modern GPU partly idle, so >1 is a real throughput win
# here - unlike on CPU, where one pass already uses every core.
GLMOCR_MAX_CONCURRENCY=3

GLMOCR_PORT=8081
GLMOCR_API_KEYS=<generate one>
```

Generate a key with:

```bash
./venv/bin/python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`GLMOCR_DEVICE=cuda` is the single most important line. It turns a silent
performance disaster into a startup error you cannot miss.

## 4. Download the weights

```bash
sudo mkdir -p /opt/models && sudo chown "$USER" /opt/models
./venv/bin/python scripts/download_model.py
```

2.5 GB, resumable. Same script as on Windows.

## 5. Verify before involving HTTP

```bash
./venv/bin/python scripts/smoke_test.py
```

Check three lines:

```
Resolved   : torch.bfloat16 on cuda:0, ...
Parameters : 1107.4M
N tokens in X.Xs (Y tok/s)
```

**`on cuda:0`, not `on cpu`.** If it says cpu, `GLMOCR_DEVICE` did not take
effect — but with `GLMOCR_DEVICE=cuda` set you would have got a `RuntimeError`
instead, which is the point of pinning it.

Watch utilisation from another shell while it runs:

```bash
watch -n 0.5 nvidia-smi
```

## 6. Run, then make it permanent

Foreground first:

```bash
./scripts/run_api.sh
curl http://localhost:8081/health/ready
curl http://localhost:8081/v1/info
```

`/v1/info` now reports an `accelerator` block:

```json
"accelerator": {
  "name": "NVIDIA L4",
  "total_memory_gb": 22.5,
  "compute_capability": "8.9",
  "cuda_version": "12.x",
  "device_count": 1
}
```

That is the authoritative confirmation you are on the GPU. Absent or empty means
CPU.

Then install the service:

```bash
sudo cp deploy/glm-ocr.service /etc/systemd/system/glm-ocr.service
sudo sed -i "s|__USER__|$USER|g; s|__ROOT__|$(pwd)|g" /etc/systemd/system/glm-ocr.service
sudo systemctl daemon-reload
sudo systemctl enable --now glm-ocr
systemctl status glm-ocr
journalctl -u glm-ocr -f
```

`TimeoutStartSec=900` in the unit matters — loading the weights takes time and
systemd would otherwise kill a healthy slow start.

## 7. Open the port

Only if something off-host needs it. On GCP:

```bash
gcloud compute instances add-tags INSTANCE --zone ZONE --tags glm-ocr
gcloud compute firewall-rules create allow-glm-ocr-8081 \
  --allow tcp:8081 --target-tags glm-ocr --source-ranges YOUR.IP/32
```

Two things learned the hard way on the Windows deployment:

- **A rule with `--target-tags` matches nothing unless the instance carries that
  tag.** Check with
  `gcloud compute instances describe INSTANCE --zone ZONE --format="get(tags.items)"`.
- **Reserve a static external IP.** Ephemeral cloud IPs change on stop/start and
  break every URL you have handed out.

---

## Tuning, once it works

With the CPU bottleneck gone, the balance shifts:

| Setting | CPU host | GPU host |
| --- | --- | --- |
| `GLMOCR_MAX_CONCURRENCY` | 1 — more only adds latency | 2–4, watch VRAM |
| `GLMOCR_MAX_IMAGE_SIDE` | 1600–2048 to survive | 3072 is affordable again |
| `GLMOCR_PDF_RENDER_DPI` | 150 | 200–300 for better accuracy |
| `GLMOCR_TORCH_DTYPE` | float32 | auto (bfloat16) |

The CPU deployment traded accuracy for speed by shrinking images. On a GPU you
can spend those pixels again — larger inputs and higher DPI directly improve
recognition of small print.

Raise `MAX_CONCURRENCY` while watching `nvidia-smi`. Back off when memory nears
capacity, or when latency per request starts climbing faster than throughput
improves.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `GLMOCR_DEVICE=cuda but torch reports no CUDA device` | Working as intended — it caught a real problem. Run `nvidia-smi`, then `./venv/bin/python -c "import torch; print(torch.version.cuda)"`. `None` means a CPU-only torch was installed: `./scripts/install.sh --gpu --recreate`. |
| Everything runs but slowly | You are on the CPU. Check `accelerator` in `/v1/info`. Set `GLMOCR_DEVICE=cuda` so this fails loudly instead. |
| `CUDA out of memory` | Lower `GLMOCR_MAX_CONCURRENCY`, then `GLMOCR_MAX_IMAGE_SIDE`. Check nothing else holds VRAM: `nvidia-smi`. |
| Service will not start, nothing in `logs/` | Failure precedes logging setup. `journalctl -u glm-ocr -n 100`. |
| Works foreground, fails under systemd | Usually `User=` or `WorkingDirectory=` wrong, so `.env` is not found. Confirm the `sed` substitutions applied: `grep -E "User|WorkingDirectory|ExecStart" /etc/systemd/system/glm-ocr.service`. |
| GPU memory not released after a restart | Expected during shutdown overlap. `unload()` calls `torch.cuda.empty_cache()`; if it persists, the old process is still alive — `systemctl status glm-ocr`. |
