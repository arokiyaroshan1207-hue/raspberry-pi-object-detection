"""Generate engineering hardware connection, architecture, and algorithm diagrams."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle


ROOT_DIR = Path(__file__).resolve().parent.parent
DIAGRAMS_DIR = ROOT_DIR / "diagrams"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#162032",
    ec: str = "#38bdf8",
    title_color: str = "#f8fafc",
    sub_color: str = "#94a3b8",
    lw: float = 1.8,
    fontsize: int = 10,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            color=title_color,
            fontsize=fontsize,
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            color=sub_color,
            fontsize=max(7.5, fontsize - 2),
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            color=title_color,
            fontsize=fontsize,
            fontweight="bold",
            zorder=4,
        )


def _wire(ax, pts, color: str, label: str = "", lx: float = 0, ly: float = 0, lw: float = 2.0, ls: str = "-"):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=2, solid_capstyle="round")
    if label:
        ax.text(
            lx,
            ly,
            label,
            fontsize=7.8,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#0b1120", edgecolor="none", alpha=0.85),
            zorder=5,
        )


def generate_hardware_diagram() -> Path:
    """Create the detailed Raspberry Pi GPIO + CSI-2 Camera hardware connection schematic."""
    fig, ax = plt.subplots(figsize=(16, 10), dpi=180)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(
        8.0,
        9.55,
        "RASPBERRY PI 4B / 5 OBJECT MONITORING SYSTEM — HARDWARE CONNECTION DIAGRAM",
        ha="center",
        va="center",
        color="#f8fafc",
        fontsize=15,
        fontweight="bold",
    )
    ax.text(
        8.0,
        9.18,
        "CSI-2 Camera Interface + 40-Pin GPIO Header (BCM Pinout) + I2C OLED + PIR + LED/Buzzer/Relay Actuators",
        ha="center",
        va="center",
        color="#94a3b8",
        fontsize=10,
    )

    # Central Raspberry Pi Board
    rpi_board = FancyBboxPatch(
        (5.5, 2.3),
        5.0,
        5.8,
        boxstyle="round,pad=0.05,rounding_size=0.22",
        facecolor="#0f3d2e",
        edgecolor="#22c55e",
        linewidth=2.5,
        zorder=2,
    )
    ax.add_patch(rpi_board)
    ax.text(8.0, 7.72, "RASPBERRY PI 4B / 5", ha="center", color="#ecfdf5", fontsize=13, fontweight="bold", zorder=4)
    ax.text(8.0, 7.38, "Quad-Core ARM Cortex-A72/A76  |  4GB/8GB RAM", ha="center", color="#86efac", fontsize=8.5, zorder=4)

    # SoC chip
    _box(ax, 6.0, 4.4, 2.35, 1.5, "Broadcom SoC", "BCM2711 / BCM2712\nPython + OpenCV Engine", fc="#1e293b", ec="#64748b", fontsize=9.2)

    # CSI-2 Camera Connector on Pi
    _box(ax, 5.7, 6.15, 1.15, 0.9, "CSI-2", "15/22-pin\nMIPI Port", fc="#111827", ec="#38bdf8", fontsize=8.5)

    # USB-C 5V Power Input on Pi
    _box(ax, 5.7, 2.55, 1.45, 0.75, "USB-C PWR", "5.1V 3.0A DC", fc="#1f2937", ec="#f59e0b", fontsize=8.5)

    # 40-pin GPIO block visualization inside Pi
    gpio_rect = Rectangle((8.65, 2.55), 1.65, 4.4, facecolor="#111827", edgecolor="#94a3b8", linewidth=1.4, zorder=3)
    ax.add_patch(gpio_rect)
    ax.text(9.47, 6.72, "GPIO 40-Pin", ha="center", color="#e2e8f0", fontsize=8.2, fontweight="bold", zorder=4)

    pin_labels = [
        ("Pin 1: 3.3V", "#fbbf24"),
        ("Pin 2: 5V", "#ef4444"),
        ("Pin 3: GPIO2 SDA", "#38bdf8"),
        ("Pin 5: GPIO3 SCL", "#38bdf8"),
        ("Pin 6: GND", "#94a3b8"),
        ("Pin 11: GPIO17", "#22c55e"),
        ("Pin 12: GPIO18 PWM", "#a855f7"),
        ("Pin 13: GPIO27", "#f59e0b"),
        ("Pin 15: GPIO22", "#ef4444"),
        ("Pin 16: GPIO23", "#fb7185"),
        ("Pin 18: GPIO24 IN", "#2dd4bf"),
    ]
    for idx, (lbl, col) in enumerate(pin_labels):
        py = 6.38 - idx * 0.345
        ax.add_patch(Circle((10.22, py), 0.055, color=col, zorder=5))
        ax.text(8.72, py, lbl, va="center", ha="left", color=col, fontsize=6.8, fontweight="bold", zorder=4)

    # LEFT SIDE: Camera, PSU, Cooling Fan, PIR
    _box(ax, 0.35, 6.1, 3.15, 1.75, "Pi Camera Module v2 / v3", "IMX219 8MP / IMX708 12MP\n960x540 @ 24-30 FPS Stream", fc="#172554", ec="#38bdf8", fontsize=10)
    _wire(ax, [(3.5, 6.60), (5.7, 6.60)], "#38bdf8", "15-Pin FFC Ribbon\n(CSI-2)", 3.85, 6.95, lw=4.0)

    _box(ax, 0.35, 4.1, 3.15, 1.35, "HC-SR501 PIR Sensor", "Hardware Motion Trigger\nVCC: 5V | OUT: GPIO24 | GND", fc="#134e4a", ec="#2dd4bf", fontsize=9.5)
    _wire(ax, [(3.5, 4.75), (4.45, 4.75), (4.45, 1.85), (10.95, 1.85), (10.95, 2.93), (10.28, 2.93)], "#2dd4bf", "GPIO24 (Pin 18) Trigger", 6.5, 1.60, lw=1.8)

    _box(ax, 0.35, 2.1, 3.15, 1.35, "5.1V 3A USB-C Power Supply", "Official RPi PSU + Surge Protection\n+ 5V PWM Cooling Fan (Pins 4 & 6)", fc="#451a03", ec="#f59e0b", fontsize=9.5)
    _wire(ax, [(3.5, 2.92), (5.7, 2.92)], "#f59e0b", "5.1V DC Rail", 3.95, 3.16, lw=2.8)

    # RIGHT SIDE: Output Actuators & Display
    _box(ax, 12.45, 7.1, 3.2, 1.3, "SSD1306 0.96\" OLED (I2C)", "128x64 Status Display (Addr 0x3C)\nVCC: 3.3V | SDA: GPIO2 | SCL: GPIO3", fc="#1e1b4b", ec="#38bdf8", fontsize=9.5)
    _wire(ax, [(10.28, 5.69), (11.2, 5.69), (11.2, 7.75), (12.45, 7.75)], "#38bdf8", "I2C1 SDA/SCL", 11.35, 7.98, lw=2.0)

    _box(ax, 12.45, 5.25, 3.2, 1.45, "Tri-Color Status LED Bank", "Green: GPIO17 (Pin 11) + 220R\nAmber: GPIO27 (Pin 13) + 220R\nRed: GPIO22 (Pin 15) + 220R -> GND", fc="#1c1917", ec="#22c55e", fontsize=9.2)
    _wire(ax, [(10.28, 4.66), (11.55, 4.66), (11.55, 6.22), (12.45, 6.22)], "#22c55e", "GPIO17", 11.68, 6.38, lw=1.8)
    _wire(ax, [(10.28, 3.97), (11.78, 3.97), (11.78, 5.95), (12.45, 5.95)], "#f59e0b", "GPIO27", 11.68, 5.60, lw=1.8)
    _wire(ax, [(10.28, 3.62), (12.0, 3.62), (12.0, 5.68), (12.45, 5.68)], "#ef4444", "GPIO22", 11.68, 5.18, lw=1.8)

    _box(ax, 12.45, 3.45, 3.2, 1.3, "Active/Passive Piezo Buzzer", "2 kHz PWM Alert Tone\nSignal: GPIO18 (Pin 12) | GND: Pin 6", fc="#2e1065", ec="#a855f7", fontsize=9.5)
    _wire(ax, [(10.28, 4.31), (11.35, 4.31), (11.35, 4.10), (12.45, 4.10)], "#a855f7", "GPIO18 PWM0", 11.35, 4.50, lw=1.8)

    _box(ax, 12.45, 1.65, 3.2, 1.35, "5V Optocoupler Relay Module", "External Siren / Door Lock Control\nIN: GPIO23 (Pin 16) | VCC: 5V | GND", fc="#4c0519", ec="#fb7185", fontsize=9.5)
    _wire(ax, [(10.28, 3.27), (11.55, 3.27), (11.55, 2.32), (12.45, 2.32)], "#fb7185", "GPIO23 Relay", 11.42, 2.52, lw=1.8)

    # Bottom Legend & Common Ground Bus
    _wire(ax, [(10.28, 5.00), (10.75, 5.00), (10.75, 1.05), (1.95, 1.05), (1.95, 2.1)], "#94a3b8", "Common Ground Bus (Pin 6 / 9 / 14 / 20)", 5.3, 0.80, lw=1.6, ls="--")

    ax.text(
        8.0,
        0.35,
        "Note: All LEDs use 220-ohm series resistors to protect 3.3V BCM GPIO pins (max 16 mA/pin). Relay uses optocoupler isolation.",
        ha="center",
        color="#cbd5e1",
        fontsize=8.5,
        style="italic",
    )

    out_png = DIAGRAMS_DIR / "hardware_connection_diagram.png"
    out_svg = DIAGRAMS_DIR / "hardware_connection_diagram.svg"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(out_svg, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def generate_architecture_diagram() -> Path:
    """Create the end-to-end layered software & hardware system architecture diagram."""
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=180)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    ax.text(7.5, 8.05, "SYSTEM ARCHITECTURE — RASPBERRY PI REAL-TIME OBJECT MONITORING", ha="center", color="#f8fafc", fontsize=14.5, fontweight="bold")
    ax.text(7.5, 7.68, "Edge Ingestion -> Adaptive Motion-Gated Vision Engine -> Kalman Tracking & Rules -> Dashboard & GPIO Hardware Output", ha="center", color="#94a3b8", fontsize=9.8)

    # Layer 1: Hardware & Ingestion
    _box(ax, 0.5, 5.1, 3.0, 2.0, "1. Edge Capture Layer", "Pi Camera CSI-2 (Picamera2)\nUSB UVC / Video Stream\nHC-SR501 PIR Sensor (GPIO24)\n960x540 BGR @ 24 FPS", fc="#172554", ec="#38bdf8", fontsize=10)

    # Layer 2: Vision Algorithm
    _box(ax, 4.1, 5.1, 3.5, 2.0, "2. AdaptiveEdgeMonitor", "CLAHE Luma Compensation\nMOG2 Shadow-Free Motion Gate\nMulti-Cue + HOG + NMS Detector\nKeyframe Refresh (Every 12 Frames)", fc="#1e1b4b", ec="#818cf8", fontsize=10)

    # Layer 3: Tracking & Spatial Rules
    _box(ax, 8.2, 5.1, 3.3, 2.0, "3. Tracker & Rule Engine", "4-State Kalman Filter [x,y,vx,vy]\nIoU + Centroid Cost Matching\nPolygon Zone Dwell Timing\nSigned Tripwire In/Out Counter", fc="#064e3b", ec="#34d399", fontsize=10)

    # Layer 4: Output & Actuation
    _box(ax, 12.0, 5.1, 2.5, 2.0, "4. Hardware Bridge", "Green/Amber/Red LEDs\nPWM Buzzer (GPIO18)\nAlarm Relay (GPIO23)\nI2C OLED + Thermal Log", fc="#4c0519", ec="#fb7185", fontsize=10)

    # Arrows across top pipeline
    for (x1, x2) in [(3.5, 4.1), (7.6, 8.2), (11.5, 12.0)]:
        ax.annotate("", xy=(x2, 6.1), xytext=(x1, 6.1), arrowprops=dict(arrowstyle="->", color="#e2e8f0", lw=2.2))

    # Bottom Layer: Dashboard & Telemetry
    _box(ax, 1.5, 1.4, 5.5, 2.5, "FastAPI Real-Time Web Dashboard", "MJPEG Live Annotated Video Feed (/video_feed)\nJSON Telemetry Polling API (/api/telemetry)\nInteractive Hardware Wiring & GPIO Pin Matrix\nClass Distribution, Event Log & CSV Export", fc="#0f172a", ec="#38bdf8", fontsize=10.5)
    _box(ax, 8.0, 1.4, 5.5, 2.5, "Persistence, Logging & Verification", "Annotated Monitoring Output Video (.mp4)\nHardware Pin Transition & Thermal CSV/JSON\nDashboard Result Analytics Charts (.png)\nAutomated Pytest Unit & Integration Suite", fc="#0f172a", ec="#f59e0b", fontsize=10.5)

    # Vertical connections from engine/tracker/hardware to dashboard & persistence
    ax.annotate("", xy=(4.25, 3.9), xytext=(5.85, 5.1), arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.0))
    ax.annotate("", xy=(9.8, 3.9), xytext=(9.8, 5.1), arrowprops=dict(arrowstyle="->", color="#34d399", lw=2.0))
    ax.annotate("", xy=(12.2, 3.9), xytext=(13.2, 5.1), arrowprops=dict(arrowstyle="->", color="#fb7185", lw=2.0))

    ax.text(7.5, 0.55, "Designed for low-latency execution on Raspberry Pi 4B / 5 (ARM64) with full offline hardware simulation fallback.", ha="center", color="#94a3b8", fontsize=9)

    out_png = DIAGRAMS_DIR / "system_architecture.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def generate_algorithm_flowchart() -> Path:
    """Create the detailed flowchart of the AdaptiveEdgeMonitor algorithm."""
    fig, ax = plt.subplots(figsize=(12, 10), dpi=180)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(6.0, 9.55, "ADAPTIVE EDGE OBJECT MONITORING ALGORITHM — FLOWCHART", ha="center", color="#f8fafc", fontsize=14, fontweight="bold")
    ax.text(6.0, 9.20, "Motion-Gated Multi-Cue Detection + Kalman-IoU Tracking + Spatial Alert State Machine", ha="center", color="#94a3b8", fontsize=9.5)

    steps = [
        (3.2, 8.15, 5.6, 0.75, "1. Frame Capture & LAB Luma Delta Check", "Read 960x540 BGR frame; apply CLAHE only if |ΔL| > 14", "#172554", "#38bdf8"),
        (3.2, 7.05, 5.6, 0.75, "2. MOG2 Background Subtraction + Shadow Removal", "Threshold >= 200 removes shadows; Morph Open/Close filters noise", "#1e1b4b", "#818cf8"),
        (3.2, 5.95, 5.6, 0.75, "3. Motion Gate Decision (ROI Proposal vs Skip)", "If no contour >= 650 px^2 and frame % 12 != 0 -> Skip Detector (Save CPU)", "#3b0764", "#c084fc"),
        (3.2, 4.85, 5.6, 0.75, "4. Multi-Cue Classifier + HOG+SVM + Class-Aware NMS", "Geometry + HSV spectral + Canny density + HOG pedestrian detection", "#064e3b", "#34d399"),
        (3.2, 3.75, 5.6, 0.75, "5. 4-State Kalman Predict & Hybrid IoU-Distance Match", "Cost = 0.65*(1 - IoU) + 0.35*(dist / max_dist); update trajectories", "#0f3d2e", "#22c55e"),
        (3.2, 2.65, 5.6, 0.75, "6. Restricted Zone Dwell & Tripwire Cross Evaluation", "Point-in-polygon dwell timer (>= 3.0s) + signed cross-product line check", "#451a03", "#f59e0b"),
        (3.2, 1.55, 5.6, 0.75, "7. State Machine -> GPIO Actuation + Web Stream", "NORMAL (Green) | MOTION (Amber) | ALERT (Red + PWM Buzzer + Relay)", "#4c0519", "#fb7185"),
    ]

    for idx, (x, y, w, h, title, sub, fc, ec) in enumerate(steps):
        _box(ax, x, y, w, h, title, sub, fc=fc, ec=ec, fontsize=9.5)
        if idx < len(steps) - 1:
            next_y = steps[idx + 1][1] + steps[idx + 1][3]
            ax.annotate("", xy=(6.0, next_y), xytext=(6.0, y), arrowprops=dict(arrowstyle="->", color="#e2e8f0", lw=1.8))

    # Side bypass arrow showing motion-gating fast path from step 3 -> step 5
    ax.plot([8.8, 10.4, 10.4, 8.8], [6.32, 6.32, 4.12, 4.12], color="#c084fc", lw=1.8, ls="--")
    ax.annotate("", xy=(8.8, 4.12), xytext=(9.2, 4.12), arrowprops=dict(arrowstyle="->", color="#c084fc", lw=1.8))
    ax.text(10.55, 5.22, "Static Frame\nFast-Path\n(~60% CPU\nSaved)", color="#e9d5ff", fontsize=8.5, fontweight="bold", va="center")

    out_png = DIAGRAMS_DIR / "algorithm_flowchart.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def main() -> None:
    DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = generate_hardware_diagram()
    p2 = generate_architecture_diagram()
    p3 = generate_algorithm_flowchart()
    print("Generated diagrams:")
    for p in (p1, p2, p3):
        print(f" - {p}")


if __name__ == "__main__":
    main()
