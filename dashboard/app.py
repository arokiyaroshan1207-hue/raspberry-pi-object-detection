"""FastAPI real-time monitoring dashboard server with MJPEG stream and hardware telemetry."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import csv
import io
import threading
import time
from typing import Any, Dict, Optional

import cv2
from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.camera_source import CameraStream
from src.config_loader import load_config
from src.hardware_bridge import HardwareBridge
from src.monitor_engine import AdaptiveObjectMonitor


ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class LiveMonitoringService:
    """Background vision + hardware loop feeding the FastAPI dashboard."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        self.config = load_config(config_path)
        self.monitor = AdaptiveObjectMonitor(self.config)
        self.hardware = HardwareBridge(self.config.get("hardware", {}))

        cam_cfg = self.config.get("camera", {})
        raw_source = str(cam_cfg.get("source", "0"))
        source_path = ROOT_DIR / raw_source
        resolved_source = str(source_path) if (not raw_source.isdigit() and raw_source.lower() != "picamera2" and source_path.exists()) else raw_source

        self.camera = CameraStream(
            source=resolved_source,
            width=int(cam_cfg.get("width", 960)),
            height=int(cam_cfg.get("height", 540)),
            fps=int(cam_cfg.get("fps", 24)),
            loop_video=bool(cam_cfg.get("loop_video", True)),
        )

        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Dict[str, Any] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._jpeg_quality = int(self.config.get("dashboard", {}).get("stream_jpeg_quality", 82))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.camera.open()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="vision-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.camera.close()
        self.hardware.close()

    def _run_loop(self) -> None:
        target_fps = max(1, int(self.config.get("camera", {}).get("fps", 24)))
        frame_period = 1.0 / target_fps

        while not self._stop_event.is_set():
            tick_start = time.perf_counter()
            ok, frame = self.camera.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            prev_temp = self.hardware.history[-1].soc_temp_c if self.hardware.history else 46.5
            hw_banner = f"GPIO:{self.hardware.mode} | SoC:{prev_temp:.1f}C"
            result = self.monitor.process_frame(frame, hw_status_text=hw_banner)

            hw_snap = self.hardware.update(
                frame_index=result.frame_index,
                system_state=result.system_state,
                active_tracks=len(result.tracks),
                fps=result.fps,
                motion_skipped=result.motion_gated_skip,
            )

            encode_ok, buf = cv2.imencode(
                ".jpg",
                result.annotated_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
            )
            jpeg_bytes = buf.tobytes() if encode_ok else None

            gate_pct = round((self.monitor.skipped_frames / max(1, self.monitor.frame_index)) * 100.0, 1)
            telemetry = {
                "system": self.config.get("system", {}),
                "frame_index": result.frame_index,
                "system_state": result.system_state,
                "fps": result.fps,
                "inference_ms": result.inference_ms,
                "motion_gate_skip_pct": gate_pct,
                "camera_backend": self.camera.backend_name,
                "active_tracks_count": len(result.tracks),
                "total_unique_objects": self.monitor.tracker.total_unique_objects,
                "total_alerts": self.monitor.total_alerts,
                "tripwire_in": self.monitor.tracker.tripwire_in_count,
                "tripwire_out": self.monitor.tracker.tripwire_out_count,
                "class_counts": result.class_counts,
                "class_peak_totals": dict(self.monitor.class_totals),
                "tracks": [
                    {
                        "track_id": t.track_id,
                        "label": t.label,
                        "confidence": t.confidence,
                        "speed_px_f": round(t.speed_px_per_frame, 2),
                        "dwell_sec": round(max(t.zone_dwell_sec.values()), 2) if t.zone_dwell_sec else 0.0,
                        "in_restricted": t.in_restricted_zone,
                        "alert_active": t.alert_active,
                    }
                    for t in result.tracks
                    if t.disappeared == 0
                ],
                "events": list(self.monitor.event_history)[:25],
                "hardware": {
                    "mode": hw_snap.mode,
                    "gpio17_green_led": hw_snap.gpio17_green_led,
                    "gpio27_amber_led": hw_snap.gpio27_amber_led,
                    "gpio22_red_led": hw_snap.gpio22_red_led,
                    "gpio18_buzzer_pwm": hw_snap.gpio18_buzzer_pwm,
                    "gpio23_relay_alarm": hw_snap.gpio23_relay_alarm,
                    "gpio24_pir_input": hw_snap.gpio24_pir_input,
                    "i2c_oled_lines": hw_snap.i2c_oled_lines,
                    "cpu_percent": hw_snap.cpu_percent,
                    "memory_percent": hw_snap.memory_percent,
                    "soc_temp_c": hw_snap.soc_temp_c,
                    "thermal_status": hw_snap.thermal_status,
                    "csi_link_status": hw_snap.csi_link_status,
                    "transitions_count": len(self.hardware.pin_transitions),
                },
            }

            with self._lock:
                if jpeg_bytes is not None:
                    self._latest_jpeg = jpeg_bytes
                self._latest_telemetry = telemetry

            elapsed = time.perf_counter() - tick_start
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest_telemetry)


service: Optional[LiveMonitoringService] = None


def create_app(start_stream: bool = True) -> FastAPI:
    """Create configured FastAPI application."""

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        global service
        service = LiveMonitoringService()
        if start_stream:
            try:
                service.start()
            except FileNotFoundError:
                # Allows dashboard UI / diagrams / results inspection even before video is generated
                pass
        yield
        if service is not None:
            service.stop()

    app = FastAPI(title="Raspberry Pi Object Monitoring Dashboard", lifespan=lifespan)

    diagrams_dir = ROOT_DIR / "diagrams"
    outputs_dir = ROOT_DIR / "outputs"
    diagrams_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    app.mount("/diagrams", StaticFiles(directory=str(diagrams_dir)), name="diagrams")
    app.mount("/outputs", StaticFiles(directory=str(outputs_dir)), name="outputs")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = TEMPLATES_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> JSONResponse:
        running = service is not None and service._thread is not None and service._thread.is_alive()
        return JSONResponse({"status": "ok", "stream_running": running})

    @app.get("/api/telemetry")
    async def telemetry() -> JSONResponse:
        if service is None:
            return JSONResponse({"status": "initializing"}, status_code=503)
        data = service.get_telemetry()
        if not data:
            return JSONResponse({"status": "waiting_for_frames", "hardware": {"mode": service.hardware.mode}})
        return JSONResponse(data)

    @app.get("/api/hardware/transitions")
    async def hardware_transitions() -> JSONResponse:
        if service is None:
            return JSONResponse({"transitions": []})
        return JSONResponse({"transitions": service.hardware.pin_transitions[-50:]})

    @app.get("/api/events.csv")
    async def export_events_csv() -> Response:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["frame", "type", "track_id", "label", "zone", "severity", "details", "timestamp"])
        if service is not None:
            for ev in service.monitor.event_history:
                writer.writerow(
                    [
                        ev["frame"],
                        ev["type"],
                        ev["track_id"],
                        ev["label"],
                        ev["zone"],
                        ev["severity"],
                        ev["details"],
                        ev["timestamp"],
                    ]
                )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=monitoring_events.csv"},
        )

    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        def _mjpeg_generator():
            while True:
                if service is None:
                    time.sleep(0.1)
                    continue
                frame_bytes = service.get_latest_jpeg()
                if frame_bytes is None:
                    time.sleep(0.05)
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                time.sleep(0.04)

        return StreamingResponse(
            _mjpeg_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app


app = create_app(start_stream=True)


if __name__ == "__main__":
    import uvicorn

    cfg = load_config()
    dash_cfg = cfg.get("dashboard", {})
    uvicorn.run(
        "dashboard.app:app",
        host=str(dash_cfg.get("host", "127.0.0.1")),
        port=int(dash_cfg.get("port", 8000)),
        reload=False,
    )
