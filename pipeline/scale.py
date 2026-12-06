"""Metric scale from printed ArUco markers.

Why markers: a browser cannot read the phone's LiDAR, and a model "estimating" size is not
allowed by the brief. A printed square of known side length gives an exact image-to-plane
homography for whatever surface it is stuck to. Everything coplanar with it (book spines on
the front of a shelf, a wall's corners) can then be measured in centimetres.

Marker IDs carry meaning so no model has to guess what a surface is:
  0-19   shelving units (stick one on the front edge of each unit, level with the spines)
  20-39  walls (one per wall, roughly chest height)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

MARKER_SIZE_CM = float(os.getenv("MARKER_SIZE_CM", "15.0"))
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, cv2.aruco.DetectorParameters())

SHELF_IDS = range(0, 20)
WALL_IDS = range(20, 40)


@dataclass
class Marker:
    id: int
    corners: np.ndarray  # 4x2 image px, order: TL, TR, BR, BL (OpenCV convention)

    @property
    def kind(self) -> str:
        if self.id in SHELF_IDS:
            return "shelf"
        if self.id in WALL_IDS:
            return "wall"
        return "unknown"

    @property
    def side_px(self) -> float:
        c = self.corners
        return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))


def detect_markers(img: np.ndarray) -> list[Marker]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    corners, ids, _ = _DETECTOR.detectMarkers(gray)
    if ids is None:
        return []
    out = []
    for c, i in zip(corners, ids.flatten()):
        pts = np.ascontiguousarray(c.reshape(4, 2), dtype=np.float32)
        cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        out.append(Marker(int(i), pts.astype(np.float64)))
    return out


def image_to_plane(marker: Marker, size_cm: float = MARKER_SIZE_CM) -> np.ndarray:
    """Homography mapping image px -> plane cm, origin at the marker's top-left corner."""
    dst = np.array([[0, 0], [size_cm, 0], [size_cm, size_cm], [0, size_cm]], dtype=np.float64)
    H, _ = cv2.findHomography(marker.corners, dst)
    return H


def apply(H: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def box_size_cm(H: np.ndarray, box_px: tuple[float, float, float, float]) -> tuple[float, float]:
    """Width and height in cm of an image box (x0, y0, x1, y1) lying on the plane of H.

    Uses the mid-lines of the box rather than its edges, which is less sensitive to a
    box that is slightly loose at the corners.
    """
    x0, y0, x1, y1 = box_px
    ym, xm = (y0 + y1) / 2, (x0 + x1) / 2
    left, right, top, bottom = apply(H, [(x0, ym), (x1, ym), (xm, y0), (xm, y1)])
    return float(np.linalg.norm(right - left)), float(np.linalg.norm(bottom - top))


def marker_quality(marker: Marker, img_shape) -> float:
    """0..1: bigger and more square-on markers give better scale."""
    h, w = img_shape[:2]
    size = min(1.0, marker.side_px / (0.08 * max(h, w)))
    c = marker.corners
    sides = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    squareness = min(sides) / max(sides)
    return float(size * squareness)
