"""Unit and integration tests for Raspberry Pi Object Monitoring System."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import cv2
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from dashboard.app import create_app
from src.config_loader import load_config
from src.detector import Detection, EdgeHybridDetector
from src.hardware_bridge import HardwareBridge
from src.monitor_engine import AdaptiveObjectMonitor
from src.tracker import KalmanCentroidTracker, compute_iou


def test_iou_computation() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50.0 / 150.0)) < 1e-6


def test_motion_gating_skips_static_frames() -> None:
    detector = EdgeHybridDetector(keyframe_interval=10, motion_min_area=500)
    static = np.full((300, 400, 3), 80, dtype=np.uint8)

    # Warm up background model
    for _ in range(5):
        detector.detect(static)

    # Non-keyframe static frame should be gated
    detector.frame_index = 6
    dets = detector.detect(static)
    assert dets == []
    assert detector.last_gating_skipped is True


def test_detector_identifies_moving_package() -> None:
    detector = EdgeHybridDetector(keyframe_interval=12, motion_min_area=400, confidence_threshold=0.4)
    bg = np.full((360, 480, 3), 65, dtype=np.uint8)
    for _ in range(15):
        detector.detect(bg)

    frame = bg.copy()
    # Cardboard package color in BGR -> tan/brown (B=72, G=125, R=175)
    cv2.rectangle(frame, (180, 140), (240, 196), (72, 125, 175), -1)
    dets = detector.detect(frame)
    assert len(dets) >= 1
    assert any(d.label == "package" for d in dets)


def test_tracker_tripwire_and_restricted_dwell_alert() -> None:
    zones = [
        {
            "id": "restricted",
            "name": "Restricted Bay",
            "type": "restricted",
            "polygon": [[200, 50], [380, 50], [380, 250], [200, 250]],
        }
    ]
    tripwire = {"name": "Perimeter", "p1": [190, 20], "p2": [190, 280]}
    tracker = KalmanCentroidTracker(dwell_alert_seconds=2.0, zones=zones, tripwire=tripwire)

    # Frame 1: left of tripwire
    tracks, ev1 = tracker.update([Detection((140, 100, 180, 180), "person", 0.9)], timestamp=0.0)
    assert len(tracks) == 1
    assert len(ev1) == 0

    # Frame 2: crossed tripwire into restricted zone
    tracks, ev2 = tracker.update([Detection((210, 100, 250, 180), "person", 0.9)], timestamp=0.5)
    ev_types = {e.event_type for e in ev2}
    assert "TRIPWIRE_CROSS" in ev_types
    assert "ZONE_INTRUSION" in ev_types
    assert (tracker.tripwire_in_count + tracker.tripwire_out_count) == 1

    # Frame 3: still inside restricted zone after dwell threshold
    tracks, ev3 = tracker.update([Detection((212, 100, 252, 180), "person", 0.9)], timestamp=2.8)
    assert any(e.event_type == "DWELL_ALERT" for e in ev3)
    assert tracks[0].alert_active is True


def test_hardware_bridge_gpio_state_machine(tmp_path: Path) -> None:
    hw = HardwareBridge({"mode": "sim", "gpio_pins": {}, "thermal": {"warning_celsius": 70.0}})
    s_norm = hw.update(1, "NORMAL", active_tracks=0, fps=30.0, motion_skipped=True, timestamp=1.0)
    assert (s_norm.gpio17_green_led, s_norm.gpio27_amber_led, s_norm.gpio22_red_led) == (1, 0, 0)
    assert s_norm.gpio23_relay_alarm == 0

    s_mot = hw.update(2, "MOTION", active_tracks=1, fps=28.0, motion_skipped=False, timestamp=2.0)
    assert (s_mot.gpio17_green_led, s_mot.gpio27_amber_led, s_mot.gpio22_red_led) == (0, 1, 0)
    assert s_mot.gpio24_pir_input == 1

    s_alrt_on = hw.update(6, "ALERT", active_tracks=1, fps=27.0, motion_skipped=False, timestamp=3.0)
    assert (s_alrt_on.gpio17_green_led, s_alrt_on.gpio27_amber_led, s_alrt_on.gpio22_red_led) == (0, 0, 1)
    assert s_alrt_on.gpio18_buzzer_pwm == 0.5
    assert s_alrt_on.gpio23_relay_alarm == 1

    # Pulse off-phase still keeps Red LED and latched relay HIGH
    s_alrt_off = hw.update(3, "ALERT", active_tracks=1, fps=27.0, motion_skipped=False, timestamp=3.1)
    assert s_alrt_off.gpio18_buzzer_pwm == 0.0
    assert s_alrt_off.gpio23_relay_alarm == 1

    # Relay releases after hold cooldown
    s_rel = hw.update(4, "NORMAL", active_tracks=0, fps=30.0, motion_skipped=True, timestamp=5.0)
    assert s_rel.gpio23_relay_alarm == 0

    exported = hw.export_results(tmp_path)
    assert Path(exported["csv"]).exists()
    assert Path(exported["json"]).exists()


def test_end_to_end_monitor_engine() -> None:
    cfg = load_config(ROOT_DIR / "config" / "settings.yaml")
    monitor = AdaptiveObjectMonitor(cfg)
    blank = np.full((540, 960, 3), 70, dtype=np.uint8)
    res = monitor.process_frame(blank, timestamp=0.1, hw_status_text="SIM")
    assert res.annotated_frame.shape == (540, 960, 3)
    assert res.system_state == "NORMAL"


def test_dashboard_routes() -> None:
    app = create_app(start_stream=False)
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Raspberry Pi Object Monitoring System" in r_home.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_csv = client.get("/api/events.csv")
        assert r_csv.status_code == 200
        assert "frame,type,track_id" in r_csv.text
