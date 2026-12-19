from __future__ import annotations

import io
import json
import os
import signal
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from local_llm_studio.config import load_settings
from local_llm_studio.server import create_app


def _poll_job(client: TestClient, job_id: str, timeout_s: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        job = res.json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.1)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


def test_fake_model_end_to_end_warm_cancel_crash_and_limits(tmp_path: Path):
    cfg = load_settings(
        {
            "LLS_DATA_DIR": str(tmp_path / "data"),
            "LLS_ENABLE_FAKE_MODEL": "1",
            "LLS_IDLE_UNLOAD_S": "60",
            "LLS_MAX_UPLOAD_MB": "1",
            "LLS_MAX_IMAGE_PIXELS": "65536",
        }
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        # Parent must not have imported torch
        assert "torch" not in sys.modules

        models = client.get("/api/models").json()["models"]
        fake = next(m for m in models if m["key"] == "fake-test")
        assert fake["available"] is True
        assert fake["status"] == "on_disk"

        # 1. Cold generation through real subprocess child
        r1 = client.post(
            "/api/jobs",
            data={
                "model_key": "fake-test",
                "task": "text-to-image",
                "params": json.dumps(
                    {"prompt": "blue square", "color": "#2244aa", "width": 64, "height": 64, "steps": 3, "step_delay_s": 0.02, "seed": 7}
                ),
            },
        )
        assert r1.status_code == 202
        j1 = _poll_job(client, r1.json()["job"]["id"])
        assert j1["status"] == "completed", j1
        assert j1["memory_strategy"] == "cpu"
        assert "abs_path" not in j1["record"]["output"]

        # Verify PNG is served and decodes properly (solid color deterministic from seed=7)
        img_resp = client.get(j1["record"]["output"]["url"])
        assert img_resp.status_code == 200
        img = Image.open(io.BytesIO(img_resp.content))
        assert img.size == (64, 64)
        expected_rgb = ((7 * 37) % 256, (7 * 73) % 256, (7 * 131) % 256)
        assert img.getpixel((0, 0)) == expected_rgb
        assert img.getpixel((63, 63)) == expected_rgb

        # 2. Warm second job reuses the same child process (cold_load_s == 0.0)
        pid_before = client.get("/api/status").json()["worker"]["worker_pid"]
        assert pid_before is not None

        r2 = client.post(
            "/api/jobs",
            data={
                "model_key": "fake-test",
                "task": "text-to-image",
                "params": json.dumps(
                    {"prompt": "warm", "color": "#119933", "width": 64, "height": 64, "steps": 2, "step_delay_s": 0.02, "seed": 8}
                ),
            },
        )
        assert r2.status_code == 202
        j2 = _poll_job(client, r2.json()["job"]["id"])
        assert j2["status"] == "completed"
        assert j2["timings"]["cold_load_s"] == 0.0
        assert client.get("/api/status").json()["worker"]["worker_pid"] == pid_before

        # 3. Cancel mid-job
        r3 = client.post(
            "/api/jobs",
            data={
                "model_key": "fake-test",
                "task": "text-to-image",
                "params": json.dumps({"prompt": "slow", "steps": 30, "step_delay_s": 0.1}),
            },
        )
        j3_id = r3.json()["job"]["id"]
        time.sleep(0.15)
        c3 = client.post(f"/api/jobs/{j3_id}/cancel")
        assert c3.status_code == 200
        j3 = _poll_job(client, j3_id)
        assert j3["status"] == "cancelled"

        # 4. Kill -9 child mid-job -> job fails cleanly and next job succeeds
        r4 = client.post(
            "/api/jobs",
            data={
                "model_key": "fake-test",
                "task": "text-to-image",
                "params": json.dumps({"prompt": "crash me", "steps": 40, "step_delay_s": 0.1}),
            },
        )
        j4_id = r4.json()["job"]["id"]
        time.sleep(0.15)
        child_pid = client.get("/api/status").json()["worker"]["worker_pid"]
        assert child_pid is not None
        os.kill(child_pid, signal.SIGKILL)
        j4 = _poll_job(client, j4_id)
        assert j4["status"] == "failed"
        assert j4["error_code"] == "WORKER_KILLED"

        # Recovery job succeeds on fresh child
        r5 = client.post(
            "/api/jobs",
            data={
                "model_key": "fake-test",
                "task": "text-to-image",
                "params": json.dumps({"prompt": "recovered", "steps": 2, "step_delay_s": 0.01}),
            },
        )
        j5 = _poll_job(client, r5.json()["job"]["id"])
        assert j5["status"] == "completed"

        # 5. Release GPU exits child
        rel = client.post("/api/gpu/release")
        assert rel.status_code == 200
        assert client.get("/api/status").json()["worker"]["worker_pid"] is None

        # 6. Upload pixel cap & size cap enforced
        big_img = Image.new("RGB", (300, 300), (255, 0, 0))  # 90,000 px > 65,536 max
        buf = io.BytesIO()
        big_img.save(buf, format="PNG")
        r_pix = client.post(
            "/api/jobs",
            data={"model_key": "fake-test", "task": "image-edit", "params": "{}"},
            files={"image": ("big.png", buf.getvalue(), "image/png")},
        )
        assert r_pix.status_code == 400
        assert "pixel" in r_pix.json()["detail"].lower()

        oversized = b"0" * (1024 * 1024 + 16)
        r_sz = client.post(
            "/api/jobs",
            data={"model_key": "fake-test", "task": "image-edit", "params": "{}"},
            files={"image": ("huge.bin", oversized, "application/octet-stream")},
        )
        assert r_sz.status_code == 413

        # 7. Gallery has all 3 completed outputs and zero abs_path
        gallery = client.get("/api/gallery").json()["items"]
        assert len(gallery) == 3
        assert all("abs_path" not in item["output"] for item in gallery)


def test_ui_assets_are_revalidated(tmp_path):
    """Browsers must revalidate the UI so an upgrade never pairs a stale app.js with a newer API."""
    from fastapi.testclient import TestClient

    from local_llm_studio.config import load_settings
    from local_llm_studio.server import create_app

    app = create_app(load_settings({"LLS_DATA_DIR": str(tmp_path)}))
    with TestClient(app) as client:
        for path in ("/", "/static/app.js", "/static/style.css"):
            response = client.get(path)
            assert response.status_code == 200, path
            assert response.headers.get("cache-control") == "no-cache", path
        page = client.get("/").text
        assert '"/static/app.js?v=' in page and '"/static/style.css?v=' in page
