# Face Restore API — Integration Guide

A standalone FastAPI microservice for AI face restoration and enhancement, built on CodeFormer (face restoration) and SwinIR (background upscaling).

**Repo:** https://github.com/zainabworkspace990-dotcom/face-restore-api

---

## What it does

Given an image with a face, it returns a restored/enhanced version:
- **Face restoration** via CodeFormer — fixes blur, low resolution, compression artifacts
- **Background upscaling** via SwinIR (4x) — sharper background, not just the face
- Runs entirely on CPU — no GPU required

---

## Setup

```powershell
git clone https://github.com/zainabworkspace990-dotcom/face-restore-api.git
cd face-restore-api
python -m venv venv
venv\Scripts\Activate.ps1        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 7860
```

First run downloads the CodeFormer + face-detection model weights automatically (a few minutes, one-time). SwinIR weights are already included in the repo.

**Requirements:** Python 3.10+, ~2GB free disk space for model weights.

---

## API Reference

### `POST /restore`

Restores and enhances a single image.

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `image` | file | yes | — | Image to restore (JPG, PNG, etc.) |
| `fidelity` | float | no | `0.7` | 0 = more natural/creative restoration, 1 = closer to original identity |

**Response:** raw image, `Content-Type: image/png`

**Example:**
```bash
curl -X POST http://localhost:7860/restore \
  -F "image=@photo.jpg" \
  -F "fidelity=0.7" \
  --output result.png
```

```javascript
// JavaScript / fetch
const form = new FormData();
form.append("image", fileInput.files[0]);
form.append("fidelity", "0.7");

const res = await fetch("http://localhost:7860/restore", {
  method: "POST",
  body: form,
});
const blob = await res.blob(); // PNG image
```

---

### `GET /health`

Health check.

**Response:**
```json
{
  "status": "ok",
  "models_loaded": true,
  "swinir_active": true
}
```

### `GET /`

Basic status check.

```json
{
  "message": "CodeFormer Face Restoration API is running",
  "swinir_active": true
}
```

---

## Integration notes

- **Stateless & synchronous** — `/restore` processes the image inline and returns the result in the same request. There's no job queue or polling; the connection stays open until processing finishes.
- **Latency** — CPU inference takes anywhere from a few seconds to 1-2 minutes depending on image size and whether SwinIR background upscaling is active. Plan your client-side timeout and loading state accordingly — don't assume this completes in a few seconds.
- **CORS** — not configured by default. If calling directly from a browser instead of proxying through your own backend, you'll need to add CORS middleware, or proxy the request through your backend server (recommended — also avoids exposing this service directly to the internet).
- **Deployment** — this is CPU/torch-heavy; use a regular container host (Docker/Railway/Render/VM), not a serverless platform with tight size or timeout limits.
- **Scaling** — this service handles one request at a time efficiently on CPU. For concurrent load, consider running multiple instances behind a load balancer, or a job queue if you expect bursty traffic.

---

## Questions / support

Contact: [your contact info]
