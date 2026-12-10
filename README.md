# Raspberry Pi Real-Time Object Monitoring System

A complete edge-AI computer vision monitoring system designed for **Raspberry Pi 4B / 5** using **Python**, **OpenCV**, **Picamera2 / UVC Camera**, **FastAPI**, and **GPIO Hardware Actuation**, featuring a custom **Motion-Gated Multi-Cue + Kalman-IoU Tracking Algorithm (`AdaptiveEdgeMonitor`)** and a real-time web dashboard.

---

## 1. System Architecture

![System Architecture](diagrams/system_architecture.png)

### Directory Layout
```text
raspberry_pi_object_monitoring/
├── config/settings.yaml                  # Camera, algorithm ROI/tripwire, GPIO pinout & dashboard config
├── src/
│   ├── config_loader.py                  # YAML configuration loader
│   ├── camera_source.py                  # Picamera2 (CSI-2), USB UVC & video file capture
│   ├── detector.py                       # AdaptiveEdgeMonitor Stage 1-2 (MOG2 motion gate + multi-cue + NMS)
│   ├── tracker.py                        # 4-state Kalman + IoU/centroid tracker + zone dwell & tripwire rules
│   ├── monitor_engine.py                 # Real-time orchestrator & HUD renderer
│   └── hardware_bridge.py                # RPi GPIOZero driver + deterministic HAL simulator & telemetry export
├── dashboard/
│   ├── app.py                            # FastAPI live MJPEG stream + telemetry & CSV export server
│   └── templates/index.html              # Live monitoring, hardware GPIO matrix, diagrams & results UI
├── diagrams/
│   ├── hardware_connection_diagram.png   # 40-pin GPIO + CSI-2 + I2C OLED + PIR + LED/Buzzer/Relay wiring
│   ├── hardware_connection_diagram.svg   # Vector schematic
│   ├── system_architecture.png           # Layered architecture diagram
│   └── algorithm_flowchart.png           # 7-step algorithm flowchart
├── outputs/
│   ├── video/monitoring_output_annotated.mp4  # Annotated monitoring output video
│   ├── video/monitoring_keyframe_strip.png    # 6-frame progression summary
│   ├── hardware/hardware_output_results.png   # GPIO logic, PWM buzzer, relay & SoC thermal trace
│   ├── hardware/hardware_telemetry.csv        # Frame-by-frame GPIO & SoC log
│   ├── hardware/hardware_transitions.json     # Pin state transition events
│   └── dashboard/dashboard_results_summary.png# Latency, active tracks, class counts & CPU-skip chart
├── scripts/
│   ├── generate_diagrams.py              # Engineering diagram generator
│   └── run_demo_and_generate_results.py  # End-to-end synthetic scenario + video/hardware/dashboard outputs
├── tests/test_monitoring_system.py       # Automated pytest unit & FastAPI integration suite
├── main.py                               # CLI entrypoint (`--mode dashboard` or `--mode batch`)
└── requirements.txt
```

---

## 2. Hardware Connection Diagram & Pinout

![Hardware Connection Diagram](diagrams/hardware_connection_diagram.png)

| Peripheral | Interface / Physical Pin | BCM GPIO | Direction | Notes |
|---|---|---|---|---|
| **Pi Camera Module v2 / v3** | CSI-2 15/22-pin FFC | MIPI CSI | Input | `Picamera2` BGR888 @ `960x540` 24 FPS |
| **Green Status LED** | Pin 11 (+ 220Ω resistor) | `GPIO 17` | Output | `HIGH` when system state is `NORMAL` |
| **Amber Motion LED** | Pin 13 (+ 220Ω resistor) | `GPIO 27` | Output | `HIGH` when moving objects are tracked (`MOTION`) |
| **Red Alert LED** | Pin 15 (+ 220Ω resistor) | `GPIO 22` | Output | `HIGH` on Restricted Zone intrusion / dwell alert (`ALERT`) |
| **Piezo Buzzer** | Pin 12 (Hardware PWM0) | `GPIO 18` | Output | 50% duty pulsed tone during `ALERT` |
| **5V Optocoupler Relay** | Pin 16 (+ 5V Pin 2, GND Pin 6) | `GPIO 23` | Output | Latched alarm/door-lock output with 1.0s hold release |
| **HC-SR501 PIR Sensor** | Pin 18 (+ 5V Pin 4, GND Pin 14) | `GPIO 24` | Input | Hardware motion wake / verification signal |
| **SSD1306 0.96" OLED** | Pins 3 & 5 (I2C1, 3.3V Pin 1) | `GPIO 2 / 3` | I2C Bus | Displays state, active tracks, FPS & SoC temperature |
| **Power & Cooling** | USB-C PSU + Pins 4 & 6 | `5.1V / GND` | Power | Official 5.1V 3A PSU + 5V cooling fan |

---

## 3. Core Object Monitoring Algorithm (`AdaptiveEdgeMonitor`)

![Algorithm Flowchart](diagrams/algorithm_flowchart.png)

Designed specifically for Raspberry Pi ARM CPUs, the pipeline avoids running expensive full-frame feature extraction on idle frames:

1. **Illumination-Compensated Pre-Processing**: Monitors mean LAB `L`-channel delta across consecutive frames and applies `CLAHE` contrast normalization only when sudden lighting shifts (`|ΔL| > 14`) occur.
2. **Shadow-Free MOG2 Motion Gating**: Uses `cv2.createBackgroundSubtractorMOG2(detectShadows=True)` with `thresh >= 200` (removing shadow level `127`) and a slow post-warmup learning rate (`lr = 0.0005`) so stationary intruders lingering in restricted zones are never absorbed into the background. Static frames skip classification (saving CPU/heat), with a periodic keyframe refresh every 12 frames.
3. **Multi-Cue ROI Classification + NMS**: Clusters active foreground contours into padded ROIs and classifies `safety_worker`, `person`, `agv_cart`, `package`, `equipment`, or `moving_object` using aspect ratio, convex hull solidity, bounding extent, HSV spectral masks, and Canny edge density, fused with OpenCV HOG (when available on OpenCV 4.x) and `cv2.dnn.NMSBoxes`.
4. **4-State Kalman + Hybrid IoU-Distance Tracker**: Predicts `[cx, cy, vx, vy]` via `cv2.KalmanFilter` and associates detections using weighted cost `0.65 * (1 - IoU) + 0.35 * (dist / max_dist)`.
5. **Spatial Rule Engine**: Computes polygon containment & per-zone dwell timers (`cv2.pointPolygonTest`) plus directional tripwire crossings using signed 2D segment cross-products (`INBOUND` / `OUTBOUND`).
6. **Hardware State Machine**: Drives `NORMAL` → `MOTION` → `ALERT` transitions directly to GPIO LEDs, PWM buzzer, relay, and I2C OLED telemetry.

---

## 4. Video, Hardware & Dashboard Output Results

### Annotated Monitoring Video Keyframes
![Monitoring Keyframe Strip](outputs/video/monitoring_keyframe_strip.png)
- Full annotated video: [`outputs/video/monitoring_output_annotated.mp4`](outputs/video/monitoring_output_annotated.mp4)

### Hardware Output Results
![Hardware Output Results](outputs/hardware/hardware_output_results.png)
- Telemetry CSV: [`outputs/hardware/hardware_telemetry.csv`](outputs/hardware/hardware_telemetry.csv)
- Transition log JSON: [`outputs/hardware/hardware_transitions.json`](outputs/hardware/hardware_transitions.json)

### Dashboard Results Summary
![Dashboard Results Summary](outputs/dashboard/dashboard_results_summary.png)
- Verified run summary (`outputs/dashboard/monitoring_run_summary.json`): **360 frames**, **13.36 ms** mean frame latency (**79.4 FPS**), **21.4%** motion-gated CPU skip, **2 inbound / 1 outbound** tripwire crossings, **3 critical alerts** (`ZONE_INTRUSION` + `DWELL_ALERT`), and clean return to `NORMAL`.

---

## 5. Quickstart

```bash
pip install -r requirements.txt

# 1. Run automated tests
pytest -v

# 2. Generate diagrams & run full demo pipeline
python scripts/generate_diagrams.py
python scripts/run_demo_and_generate_results.py

# 3. Launch live FastAPI web dashboard (http://127.0.0.1:8000)
python main.py --mode dashboard

# 4. Run headlessly on Raspberry Pi CSI camera (after setting camera.source: "picamera2")
python main.py --mode batch --input picamera2 --output outputs/video/live_capture.mp4
```
