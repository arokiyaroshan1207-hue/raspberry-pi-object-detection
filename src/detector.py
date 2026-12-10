"""Adaptive motion-gated object detection pipeline for Raspberry Pi."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single object detection output."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    label: str
    confidence: float
    source: str = "edge_hybrid"

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


def _merge_boxes(
    boxes: Sequence[Tuple[int, int, int, int]],
    frame_shape: Tuple[int, int],
    padding: int = 20,
) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping or nearby ROI bounding boxes to minimize redundant inference."""
    if not boxes:
        return []
    h, w = frame_shape
    expanded = [
        [
            max(0, x1 - padding),
            max(0, y1 - padding),
            min(w, x2 + padding),
            min(h, y2 + padding),
        ]
        for (x1, y1, x2, y2) in boxes
    ]

    merged: List[List[int]] = []
    used = [False] * len(expanded)

    for i in range(len(expanded)):
        if used[i]:
            continue
        cur = expanded[i][:]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(len(expanded)):
                if used[j]:
                    continue
                b = expanded[j]
                if not (cur[2] < b[0] or cur[0] > b[2] or cur[3] < b[1] or cur[1] > b[3]):
                    cur[0] = min(cur[0], b[0])
                    cur[1] = min(cur[1], b[1])
                    cur[2] = max(cur[2], b[2])
                    cur[3] = max(cur[3], b[3])
                    used[j] = True
                    changed = True
        merged.append(cur)

    return [(b[0], b[1], b[2], b[3]) for b in merged]


class EdgeHybridDetector:
    """
    Two-stage motion-gated object detector tailored for Raspberry Pi CPUs.

    Stage 1: Illumination-aware MOG2 background subtraction + morphological
             filtering proposes compact motion ROIs. Static frames skip heavy
             feature extraction unless a periodic keyframe refresh triggers.
    Stage 2: Multi-cue object classification inside active ROIs combining:
             - OpenCV HOG+SVM pedestrian detection on human-proportioned crops
             - Geometric + HSV spectral + Canny edge-density classification
               for packages, vehicles/AGVs, safety-vest personnel, and tools
             - Class-aware Non-Maximum Suppression (NMS)
    """

    def __init__(
        self,
        motion_min_area: int = 650,
        motion_var_threshold: int = 28,
        roi_padding: int = 24,
        keyframe_interval: int = 12,
        confidence_threshold: float = 0.42,
        nms_iou_threshold: float = 0.45,
    ) -> None:
        self.motion_min_area = motion_min_area
        self.roi_padding = roi_padding
        self.keyframe_interval = max(1, keyframe_interval)
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold

        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=motion_var_threshold,
            detectShadows=True,
        )
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self._hog = None
        if hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector"):
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self._prev_mean_luma: Optional[float] = None
        self.frame_index: int = 0
        self.last_motion_rois: List[Tuple[int, int, int, int]] = []
        self.last_gating_skipped: bool = False

    def _compensate_illumination(self, frame: np.ndarray) -> np.ndarray:
        """Apply adaptive contrast normalization only if sudden global lighting shifts occur."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        mean_luma = float(np.mean(l_channel))
        if self._prev_mean_luma is not None and abs(mean_luma - self._prev_mean_luma) > 14.0:
            l_channel = self._clahe.apply(l_channel)
            lab = cv2.merge((l_channel, a_channel, b_channel))
            frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        self._prev_mean_luma = mean_luma
        return frame

    def _extract_motion_mask(self, frame: np.ndarray) -> np.ndarray:
        """Compute cleaned foreground binary mask while preventing slow absorption of lingering objects."""
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        # Faster learning during initial 20-frame background warm-up, slow rate afterwards
        # so stationary intruders lingering in restricted zones are not absorbed.
        lr = 0.05 if self.frame_index <= 20 else 0.0005
        fg_raw = self._bg_sub.apply(blurred, learningRate=lr)
        # Keep only strong foreground (255), reject shadow level (127)
        _, fg_bin = cv2.threshold(fg_raw, 200, 255, cv2.THRESH_BINARY)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, self._kernel_open)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, self._kernel_close)
        return fg_bin

    def _classify_contour(
        self,
        frame_bgr: np.ndarray,
        roi_hsv: np.ndarray,
        roi_edges: np.ndarray,
        bbox: Tuple[int, int, int, int],
        contour: np.ndarray,
    ) -> Optional[Detection]:
        """Classify a foreground contour using shape geometry, HSV cues, and edge density."""
        x1, y1, x2, y2 = bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        area = float(cv2.contourArea(contour))
        if area < self.motion_min_area:
            return None

        aspect = h / float(w)
        extent = area / float(w * h)
        hull = cv2.convexHull(contour)
        hull_area = max(1.0, float(cv2.contourArea(hull)))
        solidity = area / hull_area

        patch_hsv = roi_hsv[y1:y2, x1:x2]
        patch_edges = roi_edges[y1:y2, x1:x2]
        edge_density = float(np.count_nonzero(patch_edges)) / float(w * h)

        # HSV color statistics for domain object recognition
        h_ch = patch_hsv[:, :, 0]
        s_ch = patch_hsv[:, :, 1]
        v_ch = patch_hsv[:, :, 2]

        # High-visibility safety vest / amber warning hue (OpenCV Hue 12..34, high sat)
        hi_vis_mask = (h_ch >= 12) & (h_ch <= 34) & (s_ch >= 110) & (v_ch >= 110)
        hi_vis_ratio = float(np.count_nonzero(hi_vis_mask)) / float(w * h)

        # Cardboard/package brown-tan hue (Hue 8..22, moderate sat)
        cardboard_mask = (h_ch >= 8) & (h_ch <= 24) & (s_ch >= 55) & (s_ch <= 210) & (v_ch >= 80)
        cardboard_ratio = float(np.count_nonzero(cardboard_mask)) / float(w * h)

        # Metallic/industrial blue-cyan or red AGV/vehicle body
        vehicle_mask = (
            ((h_ch >= 95) & (h_ch <= 130) & (s_ch >= 80))
            | (((h_ch <= 10) | (h_ch >= 170)) & (s_ch >= 110))
        )
        vehicle_ratio = float(np.count_nonzero(vehicle_mask)) / float(w * h)

        # Heuristic scoring tuned for industrial / room monitoring scenes
        if aspect >= 1.35 and h >= 65 and solidity >= 0.55:
            if hi_vis_ratio >= 0.14:
                conf = min(0.96, 0.68 + 0.8 * hi_vis_ratio + 0.1 * solidity)
                return Detection(bbox=bbox, label="safety_worker", confidence=round(conf, 3))
            conf = min(0.92, 0.58 + 0.2 * solidity + min(0.15, edge_density))
            return Detection(bbox=bbox, label="person", confidence=round(conf, 3))

        if extent >= 0.62 and solidity >= 0.78 and 0.55 <= aspect <= 1.65 and cardboard_ratio >= 0.22:
            conf = min(0.93, 0.64 + 0.45 * cardboard_ratio + 0.12 * extent)
            return Detection(bbox=bbox, label="package", confidence=round(conf, 3))

        if aspect < 1.25 and w >= 55 and area >= 2200 and (vehicle_ratio >= 0.25 or edge_density >= 0.11):
            conf = min(0.94, 0.60 + 0.5 * vehicle_ratio + 0.15 * extent)
            return Detection(bbox=bbox, label="agv_cart", confidence=round(conf, 3))

        if extent >= 0.62 and solidity >= 0.78 and 0.55 <= aspect <= 1.65:
            conf = min(0.86, 0.52 + 0.22 * extent + 0.10 * solidity)
            return Detection(bbox=bbox, label="equipment", confidence=round(conf, 3))

        # Generic tracked object fallback when motion blob is coherent
        conf = min(0.80, 0.44 + 0.25 * solidity + 0.12 * extent)
        return Detection(bbox=bbox, label="moving_object", confidence=round(conf, 3))

    def _run_hog_on_rois(
        self,
        frame: np.ndarray,
        rois: Sequence[Tuple[int, int, int, int]],
    ) -> List[Detection]:
        """Run OpenCV HOG pedestrian detector (OpenCV 4.x) when available."""
        if self._hog is None:
            return []
        detections: List[Detection] = []
        for rx1, ry1, rx2, ry2 in rois:
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw < 64 or rh < 128:
                continue
            crop = frame[ry1:ry2, rx1:rx2]
            rects, weights = self._hog.detectMultiScale(
                crop,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05,
            )
            for (hx, hy, hw, hh), weight in zip(rects, weights):
                score = float(1.0 / (1.0 + np.exp(-float(weight))))
                if score < self.confidence_threshold:
                    continue
                detections.append(
                    Detection(
                        bbox=(rx1 + int(hx), ry1 + int(hy), rx1 + int(hx + hw), ry1 + int(hy + hh)),
                        label="person",
                        confidence=round(min(0.95, score), 3),
                        source="hog_svm",
                    )
                )
        return detections

    def _apply_nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply OpenCV Non-Maximum Suppression across all candidate detections."""
        if len(detections) <= 1:
            return detections
        boxes_xywh = [
            [d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]]
            for d in detections
        ]
        scores = [float(d.confidence) for d in detections]
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh,
            scores,
            score_threshold=self.confidence_threshold,
            nms_threshold=self.nms_iou_threshold,
        )
        if len(indices) == 0:
            return []
        flat_idx = np.array(indices).flatten().tolist()
        return [detections[i] for i in flat_idx]

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect objects in a BGR frame using motion gating and keyframe fallback."""
        self.frame_index += 1
        h, w = frame.shape[:2]
        norm_frame = self._compensate_illumination(frame)
        fg_mask = self._extract_motion_mask(norm_frame)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        raw_boxes: List[Tuple[int, int, int, int]] = []
        valid_contours: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.motion_min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            bbox = (x, y, x + bw, y + bh)
            raw_boxes.append(bbox)
            valid_contours.append((bbox, cnt))

        is_keyframe = (self.frame_index % self.keyframe_interval) == 0

        if not valid_contours and not is_keyframe:
            self.last_motion_rois = []
            self.last_gating_skipped = True
            return []

        self.last_gating_skipped = False
        rois = _merge_boxes(raw_boxes, (h, w), padding=self.roi_padding)
        if is_keyframe and not rois:
            rois = [(0, 0, w, h)]
        self.last_motion_rois = rois

        hsv = cv2.cvtColor(norm_frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(norm_frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 70, 170)

        candidates: List[Detection] = []
        for bbox, cnt in valid_contours:
            det = self._classify_contour(norm_frame, hsv, edges, bbox, cnt)
            if det is not None and det.confidence >= self.confidence_threshold:
                candidates.append(det)

        # Augment with HOG pedestrian detection on larger motion ROIs
        hog_dets = self._run_hog_on_rois(norm_frame, rois)
        candidates.extend(hog_dets)

        return self._apply_nms(candidates)


class UltralyticsDetector:
    """Optional YOLOv8/YOLO11 detector for Raspberry Pi 5 or Hailo/ONNX acceleration."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.42) -> None:
        from ultralytics import YOLO  # lazy import so lightweight Pi installs stay optional

        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.last_motion_rois: List[Tuple[int, int, int, int]] = []
        self.last_gating_skipped: bool = False

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(frame, conf=self.confidence_threshold, verbose=False)
        detections: List[Detection] = []
        for res in results:
            names = res.names
            for box in res.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        label=str(names.get(cls_id, cls_id)),
                        confidence=round(conf, 3),
                        source="yolov8",
                    )
                )
        return detections


def create_detector(algorithm_cfg: dict) -> EdgeHybridDetector | UltralyticsDetector:
    """Factory that builds the configured detector backend."""
    backend = str(algorithm_cfg.get("detector_backend", "edge_hybrid")).lower()
    if backend == "yolov8_onnx":
        model_path = str(algorithm_cfg.get("model_path", "yolov8n.onnx"))
        return UltralyticsDetector(
            model_path=model_path,
            confidence_threshold=float(algorithm_cfg.get("confidence_threshold", 0.42)),
        )
    return EdgeHybridDetector(
        motion_min_area=int(algorithm_cfg.get("motion_min_area", 650)),
        motion_var_threshold=int(algorithm_cfg.get("motion_var_threshold", 28)),
        roi_padding=int(algorithm_cfg.get("roi_padding", 24)),
        keyframe_interval=int(algorithm_cfg.get("keyframe_interval", 12)),
        confidence_threshold=float(algorithm_cfg.get("confidence_threshold", 0.42)),
        nms_iou_threshold=float(algorithm_cfg.get("nms_iou_threshold", 0.45)),
    )
