"""Generate synthetic surveillance input video, run AdaptiveObjectMonitor, and export all results."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import load_config
from src.hardware_bridge import HardwareBridge
from src.monitor_engine import AdaptiveObjectMonitor


WIDTH, HEIGHT, FPS = 960, 540, 24
TOTAL_FRAMES = 360  # 15 seconds @ 24 FPS


def _build_static_background() -> np.ndarray:
    """Create a realistic indoor industrial bay floor & wall scene."""
    bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Upper wall
    bg[:135, :] = (46, 52, 62)
    cv2.line(bg, (0, 135), (WIDTH, 135), (78, 86, 98), 3)
    # Wall panels & pillar details
    for x in range(80, WIDTH, 160):
        cv2.line(bg, (x, 0), (x, 135), (60, 66, 76), 2)
        cv2.rectangle(bg, (x + 25, 28), (x + 110, 72), (55, 62, 74), -1)

    # Concrete floor gradient
    for y in range(136, HEIGHT):
        shade = int(68 + (y - 136) * 0.08)
        bg[y, :] = (shade, shade + 4, shade + 8)

    # Floor perspective tile grid
    for x in range(0, WIDTH, 90):
        cv2.line(bg, (x, 136), (x, HEIGHT), (84, 90, 96), 1)
    for y in range(180, HEIGHT, 65):
        cv2.line(bg, (0, y), (WIDTH, y), (84, 90, 96), 1)

    # Subtle fixed equipment rack in top-left corner (static background)
    cv2.rectangle(bg, (18, 65), (125, 135), (38, 44, 54), -1)
    cv2.rectangle(bg, (18, 65), (125, 135), (90, 100, 115), 1)
    return bg


def _draw_person(frame: np.ndarray, cx: int, cy: int, safety_vest: bool = False) -> None:
    """Draw an articulated human silhouette (with optional high-vis safety vest)."""
    # Head + helmet
    cv2.circle(frame, (cx, cy - 58), 13, (195, 168, 145), -1)
    if safety_vest:
        cv2.ellipse(frame, (cx, cy - 64), (15, 9), 0, 180, 360, (0, 210, 255), -1)

    # Torso
    torso_col = (20, 195, 245) if safety_vest else (140, 85, 55)
    cv2.rectangle(frame, (cx - 18, cy - 42), (cx + 18, cy + 12), torso_col, -1)
    if safety_vest:
        # Reflective silver stripes on vest
        cv2.line(frame, (cx - 17, cy - 22), (cx + 17, cy - 22), (235, 240, 245), 3)
        cv2.line(frame, (cx - 17, cy - 6), (cx + 17, cy - 6), (235, 240, 245), 3)

    # Arms & legs
    cv2.rectangle(frame, (cx - 25, cy - 38), (cx - 18, cy + 6), (80, 95, 125), -1)
    cv2.rectangle(frame, (cx + 18, cy - 38), (cx + 25, cy + 6), (80, 95, 125), -1)
    cv2.rectangle(frame, (cx - 15, cy + 12), (cx - 3, cy + 64), (45, 52, 68), -1)
    cv2.rectangle(frame, (cx + 3, cy + 12), (cx + 15, cy + 64), (45, 52, 68), -1)


def _draw_agv_cart(frame: np.ndarray, cx: int, cy: int) -> None:
    """Draw a blue/orange industrial AGV mobile robot cart."""
    cv2.rectangle(frame, (cx - 46, cy - 24), (cx + 46, cy + 20), (195, 115, 25), -1)
    cv2.rectangle(frame, (cx - 46, cy - 24), (cx + 46, cy + 20), (245, 210, 120), 2)
    # Bumper & sensor mast
    cv2.rectangle(frame, (cx - 50, cy + 10), (cx + 50, cy + 22), (25, 150, 250), -1)
    cv2.rectangle(frame, (cx - 10, cy - 42), (cx + 10, cy - 24), (70, 80, 95), -1)
    cv2.circle(frame, (cx, cy - 46), 6, (40, 235, 140), -1)
    # Wheels
    cv2.circle(frame, (cx - 30, cy + 24), 9, (25, 25, 30), -1)
    cv2.circle(frame, (cx + 30, cy + 24), 9, (25, 25, 30), -1)


def _draw_package(frame: np.ndarray, cx: int, cy: int) -> None:
    """Draw a brown cardboard logistics parcel."""
    cv2.rectangle(frame, (cx - 26, cy - 22), (cx + 26, cy + 22), (72, 125, 175), -1)
    cv2.rectangle(frame, (cx - 26, cy - 22), (cx + 26, cy + 22), (45, 85, 130), 2)
    cv2.line(frame, (cx - 26, cy), (cx + 26, cy), (120, 175, 215), 3)


def generate_input_video(out_path: Path) -> Path:
    """Synthesize a realistic multi-object surveillance test video."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_bg = _build_static_background()
    rng = np.random.default_rng(42)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))

    for f in range(TOTAL_FRAMES):
        frame = base_bg.copy()

        # Subtle camera noise
        noise = rng.integers(-3, 4, size=frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Illumination shift test around frames 105..120
        if 105 <= f <= 120:
            frame = np.clip(frame.astype(np.int16) + 22, 0, 255).astype(np.uint8)

        # Actor 1: Safety worker walks across corridor -> crosses tripwire -> dwells in Restricted Bay A
        if 35 <= f <= 265:
            if f < 130:
                t = (f - 35) / 95.0
                wx = int(110 + t * 570)
                wy = int(285 + np.sin(t * np.pi) * 20)
            elif f < 225:
                # Linger inside Restricted Bay A (triggers ZONE_INTRUSION + DWELL_ALERT > 3s)
                wx = 685 + int(4 * np.sin(f * 0.15))
                wy = 285
            else:
                t = (f - 225) / 40.0
                wx = int(685 - t * 560)
                wy = 290
            _draw_person(frame, wx, wy, safety_vest=True)

        # Actor 2: AGV Cart moves through Entry Corridor & lower lane (frames 130..295)
        if 130 <= f <= 295:
            t = (f - 130) / 165.0
            ax = int(95 + t * 490)
            ay = 405
            _draw_agv_cart(frame, ax, ay)

        # Actor 3: Logistics Package carried / placed in Entry Corridor (frames 145..280)
        if 145 <= f <= 280:
            t = min(1.0, (f - 145) / 60.0)
            px = int(150 + t * 180)
            py = 215
            _draw_package(frame, px, py)

        # Actor 4: Second visitor/person walks through Entry Corridor (frames 190..310)
        if 190 <= f <= 310:
            t = (f - 190) / 120.0
            vx = int(420 - t * 320)
            vy = 335
            _draw_person(frame, vx, vy, safety_vest=False)

        writer.write(frame)

    writer.release()
    return out_path


def _save_keyframe_strip(keyframes: dict[int, tuple[str, np.ndarray]], out_path: Path) -> None:
    """Save a 2x3 visual strip of key monitoring moments."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=160)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle(
        "REAL-TIME OBJECT MONITORING — VIDEO KEYFRAME PROGRESSION",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    items = list(keyframes.items())[:6]
    for ax, (fidx, (caption, img_bgr)) in zip(axes.flat, items):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(f"Frame #{fidx}: {caption}", color="#e2e8f0", fontsize=10, fontweight="bold")
        ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_hardware_results_chart(hardware: HardwareBridge, out_path: Path) -> None:
    """Render comprehensive GPIO hardware output results chart."""
    hist = list(hardware.history)
    frames = [s.frame_index for s in hist]
    green = [s.gpio17_green_led for s in hist]
    amber = [s.gpio27_amber_led for s in hist]
    red = [s.gpio22_red_led for s in hist]
    buzzer = [s.gpio18_buzzer_pwm for s in hist]
    relay = [s.gpio23_relay_alarm for s in hist]
    pir = [s.gpio24_pir_input for s in hist]
    temps = [s.soc_temp_c for s in hist]

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), dpi=170, sharex=True)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle(
        "HARDWARE OUTPUT RESULTS — RASPBERRY PI GPIO ACTUATORS & SOC TELEMETRY",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
    )

    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(True, color="#1f2937", linestyle="--", alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    axes[0].step(frames, green, where="post", color="#22c55e", lw=2.0, label="GPIO17 Green LED (NORMAL)")
    axes[0].step(frames, amber, where="post", color="#f59e0b", lw=2.0, label="GPIO27 Amber LED (MOTION)")
    axes[0].step(frames, red, where="post", color="#ef4444", lw=2.0, label="GPIO22 Red LED (ALERT)")
    axes[0].set_ylabel("Logic (0/1)", color="#e2e8f0")
    axes[0].set_ylim(-0.15, 1.3)
    axes[0].legend(loc="upper right", facecolor="#0f172a", labelcolor="#f1f5f9", ncol=3, fontsize=8.5)

    axes[1].step(frames, buzzer, where="post", color="#a855f7", lw=2.0, label="GPIO18 PWM Buzzer (Duty)")
    axes[1].step(frames, relay, where="post", color="#fb7185", lw=2.0, label="GPIO23 Relay Alarm (Latched)")
    axes[1].set_ylabel("Duty / State", color="#e2e8f0")
    axes[1].set_ylim(-0.15, 1.3)
    axes[1].legend(loc="upper right", facecolor="#0f172a", labelcolor="#f1f5f9", ncol=2, fontsize=8.5)

    axes[2].step(frames, pir, where="post", color="#2dd4bf", lw=2.0, label="GPIO24 HC-SR501 PIR Trigger")
    axes[2].set_ylabel("PIR Input", color="#e2e8f0")
    axes[2].set_ylim(-0.15, 1.3)
    axes[2].legend(loc="upper right", facecolor="#0f172a", labelcolor="#f1f5f9", fontsize=8.5)

    axes[3].plot(frames, temps, color="#38bdf8", lw=2.2, label="SoC Temperature (°C)")
    axes[3].axhline(70.0, color="#f59e0b", ls="--", lw=1.2, label="Thermal Warning (70°C)")
    axes[3].set_ylabel("Temp (°C)", color="#e2e8f0")
    axes[3].set_xlabel("Video Frame Index (24 FPS)", color="#e2e8f0")
    axes[3].legend(loc="upper right", facecolor="#0f172a", labelcolor="#f1f5f9", ncol=2, fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_dashboard_results_chart(
    frames: list[int],
    latencies: list[float],
    fps_vals: list[float],
    active_tracks: list[int],
    class_totals: dict[str, int],
    gate_skips: list[bool],
    events_count: int,
    monitor: AdaptiveObjectMonitor,
    out_path: Path,
) -> None:
    """Render dashboard performance & detection analytics summary chart."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=170)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle(
        "DASHBOARD RESULTS — ALGORITHM LATENCY, TRACKING, CLASS COUNTS & MOTION-GATING",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
    )

    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(True, color="#1f2937", linestyle="--", alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # 1. Inference Latency & FPS
    ax1 = axes[0, 0]
    ax1.plot(frames, latencies, color="#38bdf8", lw=1.6, label="Frame Latency (ms)")
    ax1.set_title("Per-Frame Processing Latency (ms)", color="#f1f5f9", fontweight="bold")
    ax1.set_ylabel("ms", color="#cbd5e1")
    ax1.legend(facecolor="#0f172a", labelcolor="#f1f5f9")

    # 2. Active Tracks Over Time
    ax2 = axes[0, 1]
    ax2.fill_between(frames, active_tracks, color="#22c55e", alpha=0.25)
    ax2.plot(frames, active_tracks, color="#22c55e", lw=2.0, label="Active Kalman Tracks")
    ax2.set_title("Active Tracked Objects Over Time", color="#f1f5f9", fontweight="bold")
    ax2.set_ylabel("Count", color="#cbd5e1")
    ax2.legend(facecolor="#0f172a", labelcolor="#f1f5f9")

    # 3. Class Peak Totals Bar Chart
    ax3 = axes[1, 0]
    labels = list(class_totals.keys()) or ["none"]
    vals = [class_totals.get(k, 0) for k in labels]
    bars = ax3.bar(labels, vals, color=["#22c55e", "#f59e0b", "#38bdf8", "#a855f7", "#fb7185"][: len(labels)])
    ax3.set_title("Peak Simultaneous Objects by Class", color="#f1f5f9", fontweight="bold")
    ax3.set_ylabel("Peak Count", color="#cbd5e1")
    for b, v in zip(bars, vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.05, str(v), ha="center", color="#f8fafc", fontweight="bold")

    # 4. Motion-Gating Efficiency & Key KPIs
    ax4 = axes[1, 1]
    skipped = sum(1 for s in gate_skips if s)
    active = len(gate_skips) - skipped
    ax4.pie(
        [skipped, active],
        labels=[f"Motion-Gated Skip ({skipped}f)", f"Active ROI Inference ({active}f)"],
        colors=["#38bdf8", "#f59e0b"],
        autopct="%1.1f%%",
        textprops={"color": "#f1f5f9", "fontsize": 9.5, "fontweight": "bold"},
    )
    ax4.set_title(
        f"CPU Saving Gate | Mean FPS: {np.mean(fps_vals):.1f} | Alerts: {monitor.total_alerts} | Events: {events_count}",
        color="#f1f5f9",
        fontweight="bold",
        fontsize=10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    cfg = load_config(ROOT_DIR / "config" / "settings.yaml")
    input_video = ROOT_DIR / "outputs" / "video" / "sample_monitoring_input.mp4"
    output_video = ROOT_DIR / "outputs" / "video" / "monitoring_output_annotated.mp4"

    print("1. Generating synthetic surveillance input video...")
    generate_input_video(input_video)

    print("2. Running AdaptiveObjectMonitor + HardwareBridge across all frames...")
    monitor = AdaptiveObjectMonitor(cfg)
    hardware = HardwareBridge(cfg.get("hardware", {}))

    cap = cv2.VideoCapture(str(input_video))
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))

    target_keyframes = {
        15: "Idle Normal (Motion-Gate Skip)",
        65: "Safety Worker in Entry Corridor",
        102: "Tripwire Crossing & Restricted Bay Entry",
        175: "Dwell Alert + AGV & Package Tracking",
        245: "Multi-Object Corridor + Exit",
        340: "Cleared Scene -> Normal Recovery",
    }
    captured_keyframes: dict[int, tuple[str, np.ndarray]] = {}

    frames_list: list[int] = []
    latencies: list[float] = []
    fps_vals: list[float] = []
    active_tracks: list[int] = []
    gate_skips: list[bool] = []
    total_events = 0

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        sim_ts = idx / float(FPS)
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

        frames_list.append(res.frame_index)
        latencies.append(res.inference_ms)
        fps_vals.append(res.fps)
        active_tracks.append(len(res.tracks))
        gate_skips.append(res.motion_gated_skip)
        total_events += len(res.events)

        if idx in target_keyframes:
            captured_keyframes[idx] = (target_keyframes[idx], res.annotated_frame.copy())

    cap.release()
    writer.release()

    hw_files = hardware.export_results(ROOT_DIR / "outputs" / "hardware")
    hardware.close()

    _save_keyframe_strip(captured_keyframes, ROOT_DIR / "outputs" / "video" / "monitoring_keyframe_strip.png")
    _save_hardware_results_chart(hardware, ROOT_DIR / "outputs" / "hardware" / "hardware_output_results.png")
    _save_dashboard_results_chart(
        frames_list,
        latencies,
        fps_vals,
        active_tracks,
        dict(monitor.class_totals),
        gate_skips,
        total_events,
        monitor,
        ROOT_DIR / "outputs" / "dashboard" / "dashboard_results_summary.png",
    )

    summary = {
        "frames_processed": monitor.frame_index,
        "mean_inference_ms": round(float(np.mean(latencies)), 2),
        "mean_fps": round(float(np.mean(fps_vals)), 1),
        "motion_gate_skip_pct": round(100.0 * sum(gate_skips) / max(1, len(gate_skips)), 1),
        "unique_objects_tracked": monitor.tracker.total_unique_objects,
        "tripwire_inbound": monitor.tracker.tripwire_in_count,
        "tripwire_outbound": monitor.tracker.tripwire_out_count,
        "total_critical_alerts": monitor.total_alerts,
        "total_events_emitted": total_events,
        "class_peak_totals": dict(monitor.class_totals),
        "hardware_exports": hw_files,
        "output_video": str(output_video),
    }
    summary_path = ROOT_DIR / "outputs" / "dashboard" / "monitoring_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
