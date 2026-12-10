"""Real-time monitoring engine connecting detector, tracker, HUD renderer, and telemetry."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple
import time
import cv2
import numpy as np

from .detector import Detection, create_detector
from .tracker import KalmanCentroidTracker, TrackedObject, ZoneEvent


@dataclass
class FrameResult:
    """Full output of processing a single video frame."""

    frame_index: int
    annotated_frame: np.ndarray
    detections: List[Detection]
    tracks: List[TrackedObject]
    events: List[ZoneEvent]
    system_state: str            # NORMAL, MOTION, ALERT
    inference_ms: float
    fps: float
    motion_gated_skip: bool
    class_counts: Dict[str, int]


CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (255, 195, 60),
    "safety_worker": (40, 225, 140),
    "agv_cart": (255, 140, 40),
    "package": (70, 200, 255),
    "equipment": (220, 130, 255),
    "moving_object": (180, 180, 195),
}


class AdaptiveObjectMonitor:
    """Core real-time monitoring algorithm orchestrator."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        algo_cfg = config.get("algorithm", {})
        tracker_cfg = algo_cfg.get("tracker", {})

        self.detector = create_detector(algo_cfg)
        self.tracker = KalmanCentroidTracker(
            max_disappeared=int(tracker_cfg.get("max_disappeared", 18)),
            max_distance=float(tracker_cfg.get("max_distance", 95.0)),
            iou_weight=float(tracker_cfg.get("iou_weight", 0.65)),
            dwell_alert_seconds=float(tracker_cfg.get("dwell_alert_seconds", 3.0)),
            zones=algo_cfg.get("zones", []),
            tripwire=algo_cfg.get("tripwire"),
        )

        self.frame_index = 0
        self.skipped_frames = 0
        self.total_detections = 0
        self.total_alerts = 0
        self.fps_window: Deque[float] = deque(maxlen=30)
        self.event_history: Deque[Dict[str, Any]] = deque(
            maxlen=int(config.get("dashboard", {}).get("max_events_history", 200))
        )
        self.class_totals: Counter[str] = Counter()

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: Optional[float] = None,
        hw_status_text: str = "",
    ) -> FrameResult:
        """Run one complete detect -> track -> rule-eval -> HUD-annotate cycle."""
        t0 = time.perf_counter()
        self.frame_index += 1
        now_ts = timestamp if timestamp is not None else time.time()

        detections = self.detector.detect(frame)
        if getattr(self.detector, "last_gating_skipped", False):
            self.skipped_frames += 1

        tracks, events = self.tracker.update(detections, timestamp=now_ts)

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        inference_ms = elapsed_s * 1000.0
        self.fps_window.append(1.0 / elapsed_s)
        smoothed_fps = float(sum(self.fps_window) / len(self.fps_window))

        active_counts = Counter(t.label for t in tracks if t.disappeared == 0)
        for label, count in active_counts.items():
            self.class_totals[label] = max(self.class_totals[label], count)
        self.total_detections += len(detections)

        any_alert = any(t.alert_active for t in tracks) or any(
            ev.severity == "CRITICAL" for ev in events
        )
        if any_alert:
            system_state = "ALERT"
        elif len(tracks) > 0:
            system_state = "MOTION"
        else:
            system_state = "NORMAL"

        for ev in events:
            if ev.severity == "CRITICAL":
                self.total_alerts += 1
            self.event_history.appendleft(
                {
                    "frame": self.frame_index,
                    "type": ev.event_type,
                    "track_id": ev.track_id,
                    "label": ev.label,
                    "zone": ev.zone_name,
                    "severity": ev.severity,
                    "details": ev.details,
                    "timestamp": round(ev.timestamp, 3),
                }
            )

        annotated = self._render_hud(
            frame=frame,
            tracks=tracks,
            system_state=system_state,
            inference_ms=inference_ms,
            fps=smoothed_fps,
            hw_status_text=hw_status_text,
        )

        return FrameResult(
            frame_index=self.frame_index,
            annotated_frame=annotated,
            detections=detections,
            tracks=tracks,
            events=events,
            system_state=system_state,
            inference_ms=round(inference_ms, 2),
            fps=round(smoothed_fps, 1),
            motion_gated_skip=bool(getattr(self.detector, "last_gating_skipped", False)),
            class_counts=dict(active_counts),
        )

    def _render_hud(
        self,
        frame: np.ndarray,
        tracks: List[TrackedObject],
        system_state: str,
        inference_ms: float,
        fps: float,
        hw_status_text: str,
    ) -> np.ndarray:
        """Draw zones, tripwire, motion ROIs, Kalman trajectories, and telemetry HUD."""
        canvas = frame.copy()
        overlay = frame.copy()
        h, w = canvas.shape[:2]

        # 1. Monitored and restricted polygons
        for zone in self.tracker.zones:
            poly = np.array(zone["polygon"], dtype=np.int32)
            is_restricted = zone.get("type") == "restricted"
            color = (45, 60, 240) if is_restricted else (40, 200, 120)
            cv2.fillPoly(overlay, [poly], color)
            cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)
            zx, zy = int(poly[0][0]) + 8, int(poly[0][1]) + 22
            cv2.putText(
                canvas,
                str(zone["name"]).upper(),
                (zx, zy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)

        # 2. Active motion ROI proposals (subtle dashed/thin cyan box)
        for rx1, ry1, rx2, ry2 in getattr(self.detector, "last_motion_rois", []):
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (210, 190, 40), 1, cv2.LINE_AA)

        # 3. Tripwire line
        if self.tracker.tripwire:
            p1 = tuple(int(v) for v in self.tracker.tripwire["p1"])
            p2 = tuple(int(v) for v in self.tracker.tripwire["p2"])
            cv2.line(canvas, p1, p2, (0, 215, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"LINE IN:{self.tracker.tripwire_in_count} OUT:{self.tracker.tripwire_out_count}",
                (p1[0] - 85, max(28, p1[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 215, 255),
                1,
                cv2.LINE_AA,
            )

        # 4. Tracked objects, trajectories, and Kalman velocity vectors
        for tr in tracks:
            if tr.disappeared > 4:
                continue
            x1, y1, x2, y2 = tr.bbox
            color = (40, 50, 255) if tr.alert_active else CLASS_COLORS.get(tr.label, (200, 200, 200))

            # Trajectory trail
            pts = list(tr.trajectory)
            for idx in range(1, len(pts)):
                thickness = max(1, int(idx / max(1, len(pts)) * 3))
                cv2.line(canvas, pts[idx - 1], pts[idx], color, thickness, cv2.LINE_AA)

            # Bounding box with corner accents
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # Velocity arrow from centroid
            cx, cy = tr.centroid
            vx, vy = tr.velocity
            tip = (int(round(cx + vx * 5.0)), int(round(cy + vy * 5.0)))
            cv2.arrowedLine(
                canvas,
                (int(round(cx)), int(round(cy))),
                tip,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
                tipLength=0.3,
            )

            # Label badge
            dwell_max = max(tr.zone_dwell_sec.values()) if tr.zone_dwell_sec else 0.0
            tag = f"ID:{tr.track_id} {tr.label} {tr.confidence:.2f}"
            if dwell_max > 0.2:
                tag += f" [{dwell_max:.1f}s]"
            if tr.alert_active:
                tag = "! " + tag

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            ly1 = max(24, y1 - th - 10)
            cv2.rectangle(canvas, (x1, ly1), (x1 + tw + 10, ly1 + th + 8), color, -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 5, ly1 + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (15, 15, 20),
                1,
                cv2.LINE_AA,
            )

        # 5. Top telemetry bar
        cv2.rectangle(canvas, (0, 0), (w, 34), (18, 22, 30), -1)
        state_color = {
            "NORMAL": (60, 215, 115),
            "MOTION": (0, 200, 255),
            "ALERT": (55, 65, 255),
        }.get(system_state, (200, 200, 200))

        cv2.circle(canvas, (18, 17), 7, state_color, -1)
        gate_pct = (self.skipped_frames / max(1, self.frame_index)) * 100.0
        hud_left = (
            f"STATE:{system_state} | TRACKS:{len(tracks)} | "
            f"FPS:{fps:4.1f} | LAT:{inference_ms:4.1f}ms | GATE-SKIP:{gate_pct:4.1f}%"
        )
        cv2.putText(
            canvas,
            hud_left,
            (34, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 240, 248),
            1,
            cv2.LINE_AA,
        )

        if hw_status_text:
            cv2.putText(
                canvas,
                hw_status_text,
                (max(520, w - 340), 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (165, 210, 255),
                1,
                cv2.LINE_AA,
            )

        return canvas
