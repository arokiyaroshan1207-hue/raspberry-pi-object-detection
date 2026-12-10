"""Unified camera ingestion for Pi Camera Module (Picamera2), USB webcam, and video files."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np


class CameraStream:
    """Reads frames from Raspberry Pi CSI camera, OpenCV UVC camera, or video file."""

    def __init__(
        self,
        source: str | int = 0,
        width: int = 960,
        height: int = 540,
        fps: int = 24,
        loop_video: bool = True,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.loop_video = loop_video

        self._picam2 = None
        self._cap: Optional[cv2.VideoCapture] = None
        self.backend_name = "uninitialized"
        self.frame_count = 0

    def open(self) -> None:
        """Initialize the best available camera/video backend."""
        # Try native Raspberry Pi CSI camera if source is "picamera2" or integer index on RPi
        if str(self.source).lower() == "picamera2":
            from picamera2 import Picamera2

            cam = Picamera2()
            cfg = cam.create_preview_configuration(
                main={"size": (self.width, self.height), "format": "BGR888"}
            )
            cam.configure(cfg)
            cam.start()
            self._picam2 = cam
            self.backend_name = "picamera2_csi"
            return

        src = int(self.source) if str(self.source).isdigit() else str(self.source)
        if isinstance(src, str) and not Path(src).exists():
            raise FileNotFoundError(f"Video source not found: {src}")

        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera/video source: {src}")
        if isinstance(src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.backend_name = f"opencv_uvc_{src}"
        else:
            self.backend_name = "opencv_video_file"
        self._cap = cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read next BGR frame resized to configured stream dimensions."""
        if self._picam2 is not None:
            frame = self._picam2.capture_array()
            self.frame_count += 1
            return True, frame

        if self._cap is None:
            return False, None

        ok, frame = self._cap.read()
        if not ok and self.loop_video and self.backend_name == "opencv_video_file":
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()

        if not ok or frame is None:
            return False, None

        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

        self.frame_count += 1
        return True, frame

    def close(self) -> None:
        if self._picam2 is not None:
            self._picam2.stop()
            self._picam2 = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
