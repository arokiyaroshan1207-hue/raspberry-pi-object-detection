"""Main CLI entrypoint for the Raspberry Pi Object Monitoring System."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import uvicorn

from src.camera_source import CameraStream
from src.config_loader import load_config
from src.hardware_bridge import HardwareBridge
from src.monitor_engine import AdaptiveObjectMonitor


def run_batch(config_path: str | None, input_source: str | None, output_video: str, max_frames: int) -> None:
    """Process a video or camera stream headlessly and save annotated output + hardware logs."""
    cfg = load_config(config_path)
    src = input_source or str(cfg["camera"]["source"])
    cam_cfg = cfg["camera"]

    cam = CameraStream(
        source=src,
        width=int(cam_cfg.get("width", 960)),
        height=int(cam_cfg.get("height", 540)),
        fps=int(cam_cfg.get("fps", 24)),
        loop_video=False,
    )
    cam.open()

    monitor = AdaptiveObjectMonitor(cfg)
    hardware = HardwareBridge(cfg.get("hardware", {}))

    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(out_path),
        fourcc,
        float(cam_cfg.get("fps", 24)),
        (int(cam_cfg.get("width", 960)), int(cam_cfg.get("height", 540))),
    )

    try:
        idx = 0
        while max_frames <= 0 or idx < max_frames:
            ok, frame = cam.read()
            if not ok or frame is None:
                break
            idx += 1
            sim_ts = idx / float(cam_cfg.get("fps", 24))
            prev_temp = hardware.history[-1].soc_temp_c if hardware.history else 46.5
            res = monitor.process_frame(
                frame,
                timestamp=sim_ts,
                hw_status_text=f"GPIO:{hardware.mode} | SoC:{prev_temp:.1f}C",
            )
            hardware.update(
                frame_index=res.frame_index,
                system_state=res.system_state,
                active_tracks=len(res.tracks),
                fps=res.fps,
                motion_skipped=res.motion_gated_skip,
                timestamp=sim_ts,
            )
            writer.write(res.annotated_frame)
    finally:
        writer.release()
        cam.close()
        hardware.export_results(Path("outputs/hardware"))
        hardware.close()

    print(f"Processed {monitor.frame_index} frames -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi Object Monitoring System")
    parser.add_argument("--mode", choices=["dashboard", "batch"], default="dashboard")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    parser.add_argument("--input", default=None, help="Camera index, 'picamera2', or video file")
    parser.add_argument("--output", default="outputs/video/monitoring_output_annotated.mp4")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "batch":
        run_batch(args.config, args.input, args.output, args.max_frames)
    else:
        cfg = load_config(args.config)
        dash = cfg.get("dashboard", {})
        uvicorn.run(
            "dashboard.app:app",
            host=str(dash.get("host", "127.0.0.1")),
            port=int(dash.get("port", 8000)),
            reload=False,
        )


if __name__ == "__main__":
    main()
