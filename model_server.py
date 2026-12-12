import asyncio
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import requests
import torch
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from engine import InfiniteTalkEngine

INTERNAL_SECRET = os.environ.get("INTERNAL_SECRET", "").strip()
GPU_HOURLY_USD = float(os.environ.get("GPU_HOURLY_USD", "0.52"))
CLOUDFLARE_API_URL = os.environ.get("CLOUDFLARE_API_URL", "").strip().rstrip("/")

app = FastAPI(title="InfiniteTalk 14B GPU Worker", version="1.0.0")
engine = InfiniteTalkEngine()
render_executor = ThreadPoolExecutor(max_workers=1)
_poll_stop = threading.Event()


def _pull_loop():
    """Poll Cloudflare Worker over standard HTTPS 443 to claim & process queued jobs (NAT/port-agnostic)."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    claim_url = f"{CLOUDFLARE_API_URL}/v1/internal/jobs/claim"
    print(f"[Worker] Pull-mode poller active -> {claim_url}", flush=True)
    while not _poll_stop.is_set():
        try:
            r = requests.post(claim_url, json={"worker_gpu": gpu_name}, headers=_cf_headers(), timeout=15)
            if r.status_code == 200:
                job = r.json().get("job")
                if job:
                    print(f"[Worker] Claimed job {job['job_id']} from Cloudflare queue", flush=True)
                    _execute_render(job["job_id"], job)
                    continue
        except Exception as e:
            print(f"[Worker] Poll error: {e}", flush=True)
        _poll_stop.wait(2.5)


def _cf_headers(extra: Optional[dict] = None) -> dict:
    h = {"User-Agent": "AvatarGPUWorker/1.0"}
    if INTERNAL_SECRET:
        h["X-Internal-Secret"] = INTERNAL_SECRET
    if extra:
        h.update(extra)
    return h


def post_status(status_url: Optional[str], payload: dict):
    if not status_url:
        return
    try:
        requests.post(
            status_url,
            json=payload,
            headers=_cf_headers(),
            timeout=30,
        )
    except Exception as e:
        print(f"[Worker] Status callback failed: {e}", flush=True)


@app.on_event("startup")
def on_startup():
    if os.environ.get("PRELOAD_MODEL", "1") == "1":
        engine.load()
    if CLOUDFLARE_API_URL:
        t = threading.Thread(target=_pull_loop, daemon=True)
        t.start()
    print("AVATAR_WORKER_READY", flush=True)


@app.api_route("/health", methods=["GET", "POST"])
def health():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    return {
        "status": "ok",
        "loaded": engine._loaded,
        "gpu": gpu,
        "vram_total_gb": vram_total,
        "fp8": engine.use_fp8,
        "sage_attention": engine.sage_enabled,
    }


def _execute_render(job_id: str, data: dict) -> dict:
    image_url = data["image_url"]
    audio_url = data["audio_url"]
    upload_url = data.get("upload_url")
    status_url = data.get("status_url")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    post_status(status_url, {"status": "processing", "worker_gpu": gpu_name})

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "input_img.jpg")
            aud_path = os.path.join(tmpdir, "input_audio.bin")
            out_path = os.path.join(tmpdir, f"{job_id}.mp4")

            hdrs = _cf_headers()

            r_img = requests.get(image_url, headers=hdrs, timeout=60)
            r_img.raise_for_status()
            Path(img_path).write_bytes(r_img.content)

            r_aud = requests.get(audio_url, headers=hdrs, timeout=60)
            r_aud.raise_for_status()
            Path(aud_path).write_bytes(r_aud.content)

            metrics = engine.render(
                image_path=img_path,
                audio_path=aud_path,
                output_path=out_path,
                prompt=data.get("prompt", "A realistic person speaking naturally to the camera."),
                duration_sec=data.get("duration_sec"),
                aspect_ratio=data.get("aspect_ratio", "9:16"),
                upscale_1080p=bool(data.get("upscale_1080p", True)),
                sample_steps=int(data.get("steps", 4)),
                seed=int(data.get("seed", 42)),
            )

            est_cost = round(metrics["gpu_seconds"] * (GPU_HOURLY_USD / 3600.0), 5)
            metrics["est_cost_usd"] = est_cost

            if upload_url:
                with open(out_path, "rb") as f:
                    up = requests.put(
                        upload_url,
                        data=f,
                        headers=_cf_headers({"Content-Type": "video/mp4"}),
                        timeout=120,
                    )
                    up.raise_for_status()

            post_status(
                status_url,
                {
                    "status": "completed",
                    "gpu_seconds": metrics["gpu_seconds"],
                    "video_duration_sec": metrics["video_duration_sec"],
                    "est_cost_usd": est_cost,
                    "output_resolution": metrics["output_resolution"],
                    "worker_gpu": metrics["worker_gpu"],
                },
            )
            return {"ok": True, "job_id": job_id, "metrics": metrics}
    except Exception as e:
        import gc
        import traceback
        traceback.print_exc()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        err_msg = f"{type(e).__name__}: {e}"
        print(f"[Worker] Job {job_id} FAILED: {err_msg}", flush=True)
        post_status(status_url, {"status": "failed", "error": err_msg})
        return {"ok": False, "job_id": job_id, "error": err_msg}


@app.post("/v1/render")
async def render_job(request: Request, x_internal_secret: Optional[str] = Header(default=None)):
    raw = await request.json()
    data = raw.get("payload", raw) if isinstance(raw, dict) else {}

    if INTERNAL_SECRET and x_internal_secret != INTERNAL_SECRET:
        if data.get("internal_secret") != INTERNAL_SECRET:
            raise HTTPException(status_code=401, detail="Unauthorized worker request")

    if not data.get("image_url") or not data.get("audio_url"):
        raise HTTPException(status_code=400, detail="image_url and audio_url are required")

    job_id = data.get("job_id", f"local_{int(time.time())}")
    future = render_executor.submit(_execute_render, job_id, data)

    # Stream NDJSON heartbeats so Cloudflare Workers & Vast PyWorker hold the slot cleanly without timing out
    async def event_stream():
        yield json.dumps({"status": "accepted", "job_id": job_id}) + "\n"
        while not future.done():
            await asyncio.sleep(10)
            if not future.done():
                yield json.dumps({"status": "working", "job_id": job_id}) + "\n"
        res = future.result()
        yield json.dumps(res) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
