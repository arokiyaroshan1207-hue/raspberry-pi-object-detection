"""Kalman-smoothed IoU + Centroid Multi-Object Tracker with Zone & Tripwire Analytics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple
import time
import cv2
import numpy as np

from .detector import Detection


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = float(inter_w * inter_h)
    if inter_area == 0.0:
        return 0.0

    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _segments_cross_side(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> float:
    """Signed 2D cross product indicating which side of segment AB point P lies on."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> bool:
    """Check whether segment (p1->p2) crosses segment (a->b)."""
    d1 = _segments_cross_side(p1, a, b)
    d2 = _segments_cross_side(p2, a, b)
    d3 = _segments_cross_side(a, p1, p2)
    d4 = _segments_cross_side(b, p1, p2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def _create_kalman(cx: float, cy: float) -> cv2.KalmanFilter:
    """Create a 4-state [cx, cy, vx, vy] constant-velocity Kalman filter."""
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    kf.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.04
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
    return kf


@dataclass
class TrackedObject:
    """Persistent tracked object with Kalman state, trajectory, and zone metrics."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    label: str
    confidence: float
    kalman: cv2.KalmanFilter
    predicted_centroid: Tuple[float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)
    disappeared: int = 0
    hits: int = 1
    created_ts: float = field(default_factory=time.time)
    last_seen_ts: float = field(default_factory=time.time)
    trajectory: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=40))
    zone_enter_ts: Dict[str, float] = field(default_factory=dict)
    zone_dwell_sec: Dict[str, float] = field(default_factory=dict)
    crossed_tripwire: bool = False
    in_restricted_zone: bool = False
    alert_active: bool = False

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def speed_px_per_frame(self) -> float:
        return float(np.hypot(self.velocity[0], self.velocity[1]))


@dataclass(frozen=True)
class ZoneEvent:
    """Event emitted when a track enters a zone, exceeds dwell limit, or crosses tripwire."""

    event_type: str  # ZONE_INTRUSION, DWELL_ALERT, TRIPWIRE_CROSS
    track_id: int
    label: str
    zone_name: str
    severity: str    # INFO, WARNING, CRITICAL
    details: str
    timestamp: float


class KalmanCentroidTracker:
    """
    Hybrid Kalman + IoU + Centroid multi-object tracker.

    Combines predicted Kalman positions with bounding-box IoU so fast-moving
    objects or brief 1-2 frame detector dropouts keep consistent Track IDs.
    """

    def __init__(
        self,
        max_disappeared: int = 18,
        max_distance: float = 95.0,
        iou_weight: float = 0.65,
        dwell_alert_seconds: float = 3.0,
        zones: Optional[Sequence[dict]] = None,
        tripwire: Optional[dict] = None,
    ) -> None:
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.iou_weight = iou_weight
        self.dwell_alert_seconds = dwell_alert_seconds
        self.zones = list(zones or [])
        self.tripwire = tripwire

        self._next_id = 1
        self.tracks: Dict[int, TrackedObject] = {}
        self.tripwire_in_count = 0
        self.tripwire_out_count = 0
        self.total_unique_objects = 0

    def _register(self, det: Detection, now_ts: float) -> TrackedObject:
        cx, cy = det.centroid
        kf = _create_kalman(cx, cy)
        track = TrackedObject(
            track_id=self._next_id,
            bbox=det.bbox,
            label=det.label,
            confidence=det.confidence,
            kalman=kf,
            predicted_centroid=(cx, cy),
            created_ts=now_ts,
            last_seen_ts=now_ts,
        )
        track.trajectory.append((int(round(cx)), int(round(cy))))
        self.tracks[self._next_id] = track
        self._next_id += 1
        self.total_unique_objects += 1
        return track

    def _evaluate_spatial_rules(
        self,
        track: TrackedObject,
        prev_centroid: Optional[Tuple[float, float]],
        now_ts: float,
    ) -> List[ZoneEvent]:
        events: List[ZoneEvent] = []
        cx, cy = track.centroid
        track.in_restricted_zone = False
        track.alert_active = False

        # 1. Zone polygon containment & dwell timing
        for zone in self.zones:
            z_id = str(zone["id"])
            z_name = str(zone["name"])
            z_type = str(zone.get("type", "monitored"))
            poly = np.array(zone["polygon"], dtype=np.int32)
            inside = cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0

            if inside:
                if z_id not in track.zone_enter_ts:
                    track.zone_enter_ts[z_id] = now_ts
                    if z_type == "restricted":
                        events.append(
                            ZoneEvent(
                                event_type="ZONE_INTRUSION",
                                track_id=track.track_id,
                                label=track.label,
                                zone_name=z_name,
                                severity="CRITICAL",
                                details=f"Track #{track.track_id} ({track.label}) entered {z_name}",
                                timestamp=now_ts,
                            )
                        )
                dwell = now_ts - track.zone_enter_ts[z_id]
                prev_dwell = track.zone_dwell_sec.get(z_id, 0.0)
                track.zone_dwell_sec[z_id] = dwell

                if z_type == "restricted":
                    track.in_restricted_zone = True
                    track.alert_active = True
                    if prev_dwell < self.dwell_alert_seconds <= dwell:
                        events.append(
                            ZoneEvent(
                                event_type="DWELL_ALERT",
                                track_id=track.track_id,
                                label=track.label,
                                zone_name=z_name,
                                severity="CRITICAL",
                                details=(
                                    f"Track #{track.track_id} ({track.label}) exceeded "
                                    f"{self.dwell_alert_seconds:.1f}s dwell in {z_name}"
                                ),
                                timestamp=now_ts,
                            )
                        )
            else:
                track.zone_enter_ts.pop(z_id, None)
                track.zone_dwell_sec.pop(z_id, None)

        # 2. Directional tripwire crossing check
        if self.tripwire and prev_centroid is not None and not track.crossed_tripwire:
            a = tuple(float(v) for v in self.tripwire["p1"])
            b = tuple(float(v) for v in self.tripwire["p2"])
            if _segments_intersect(prev_centroid, (cx, cy), a, b):
                side_after = _segments_cross_side((cx, cy), a, b)
                direction = "INBOUND" if side_after < 0 else "OUTBOUND"
                if direction == "INBOUND":
                    self.tripwire_in_count += 1
                else:
                    self.tripwire_out_count += 1
                track.crossed_tripwire = True
                events.append(
                    ZoneEvent(
                        event_type="TRIPWIRE_CROSS",
                        track_id=track.track_id,
                        label=track.label,
                        zone_name=str(self.tripwire.get("name", "Perimeter")),
                        severity="WARNING",
                        details=(
                            f"Track #{track.track_id} ({track.label}) crossed "
                            f"{self.tripwire.get('name', 'Perimeter')} [{direction}]"
                        ),
                        timestamp=now_ts,
                    )
                )

        return events

    def update(
        self,
        detections: Sequence[Detection],
        timestamp: Optional[float] = None,
    ) -> Tuple[List[TrackedObject], List[ZoneEvent]]:
        """Update tracks with current frame detections and return active tracks + events."""
        now_ts = timestamp if timestamp is not None else time.time()
        events: List[ZoneEvent] = []

        # Step 1: Predict next Kalman state for every active track
        for track in self.tracks.values():
            pred = track.kalman.predict()
            track.predicted_centroid = (float(pred[0, 0]), float(pred[1, 0]))
            track.velocity = (float(pred[2, 0]), float(pred[3, 0]))

        if not self.tracks:
            for det in detections:
                tr = self._register(det, now_ts)
                events.extend(self._evaluate_spatial_rules(tr, None, now_ts))
            return list(self.tracks.values()), events

        if not detections:
            stale_ids: List[int] = []
            for tid, track in self.tracks.items():
                track.disappeared += 1
                if track.disappeared > self.max_disappeared:
                    stale_ids.append(tid)
            for tid in stale_ids:
                del self.tracks[tid]
            return list(self.tracks.values()), events

        # Step 2: Build hybrid assignment score matrix (lower cost = better match)
        track_ids = list(self.tracks.keys())
        n_tracks = len(track_ids)
        n_dets = len(detections)
        cost_matrix = np.full((n_tracks, n_dets), 1e6, dtype=np.float32)

        for r, tid in enumerate(track_ids):
            tr = self.tracks[tid]
            px, py = tr.predicted_centroid
            for c, det in enumerate(detections):
                dcx, dcy = det.centroid
                dist = float(np.hypot(px - dcx, py - dcy))
                iou = compute_iou(tr.bbox, det.bbox)
                if dist <= self.max_distance or iou > 0.15:
                    norm_dist = min(1.0, dist / max(1.0, self.max_distance))
                    cost = self.iou_weight * (1.0 - iou) + (1.0 - self.iou_weight) * norm_dist
                    cost_matrix[r, c] = cost

        # Greedy global minimum matching on valid pairs
        matched_tracks = set()
        matched_dets = set()
        candidate_pairs = [
            (float(cost_matrix[r, c]), r, c)
            for r in range(n_tracks)
            for c in range(n_dets)
            if cost_matrix[r, c] < 1.0
        ]
        candidate_pairs.sort(key=lambda item: item[0])

        for _, r, c in candidate_pairs:
            if r in matched_tracks or c in matched_dets:
                continue
            matched_tracks.add(r)
            matched_dets.add(c)

            tid = track_ids[r]
            tr = self.tracks[tid]
            det = detections[c]
            prev_centroid = tr.centroid

            dcx, dcy = det.centroid
            meas = np.array([[np.float32(dcx)], [np.float32(dcy)]], dtype=np.float32)
            corrected = tr.kalman.correct(meas)
            tr.velocity = (float(corrected[2, 0]), float(corrected[3, 0]))
            tr.bbox = det.bbox
            tr.label = det.label if det.confidence >= tr.confidence * 0.85 else tr.label
            tr.confidence = round(0.6 * det.confidence + 0.4 * tr.confidence, 3)
            tr.disappeared = 0
            tr.hits += 1
            tr.last_seen_ts = now_ts
            tr.trajectory.append((int(round(dcx)), int(round(dcy))))
            events.extend(self._evaluate_spatial_rules(tr, prev_centroid, now_ts))

        # Step 3: Age unmatched tracks & drop stale ones
        stale_ids = []
        for r, tid in enumerate(track_ids):
            if r not in matched_tracks:
                tr = self.tracks[tid]
                tr.disappeared += 1
                if tr.disappeared > self.max_disappeared:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self.tracks[tid]

        # Step 4: Register unmatched detections as new tracks
        for c, det in enumerate(detections):
            if c not in matched_dets:
                tr = self._register(det, now_ts)
                events.extend(self._evaluate_spatial_rules(tr, None, now_ts))

        return list(self.tracks.values()), events
