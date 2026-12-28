"""Camera-based object detector.

This is the robot's vision model. It receives a BGR frame and returns a label.
A real robot would swap this class for YOLO / SSD / a TensorRT engine; the
brain only depends on `detect(frame) -> Detection`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import TARGET_FRUITS
from robot_brain.world import TABLE_COLOR_BGR


@dataclass
class Detection:
    label: str
    confidence: float
    is_fruit: bool
    bbox: tuple[int, int, int, int]
    features: dict


class ObjectDetector:
    """Find the table object in a close-up frame and classify it."""

    def detect(self, frame: np.ndarray) -> Detection:
        mask = self._foreground_mask(frame)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return Detection("unknown", 0.0, False, (0, 0, 0, 0), {})

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < 80:
            return Detection("unknown", 0.0, False, (0, 0, 0, 0), {})

        x, y, w, h = cv2.boundingRect(contour)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull)) or 1.0
        peri = float(cv2.arcLength(contour, True)) or 1.0
        circularity = float(4.0 * np.pi * area / (peri * peri))
        solidity = area / hull_area
        aspect = w / float(h or 1)

        object_pixels = frame[mask > 0]
        mean_bgr = object_pixels.mean(axis=0)
        hsv = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
        hue, sat, val = int(hsv[0]), int(hsv[1]), int(hsv[2])

        features = {
            "hue": hue,
            "sat": sat,
            "val": val,
            "circularity": round(circularity, 3),
            "solidity": round(solidity, 3),
            "aspect": round(aspect, 3),
            "area": int(area),
            "mean_bgr": [round(float(c), 1) for c in mean_bgr],
        }
        label, confidence = self._classify(features)
        return Detection(
            label=label,
            confidence=confidence,
            is_fruit=label in TARGET_FRUITS,
            bbox=(x, y, w, h),
            features=features,
        )

    def _foreground_mask(self, frame: np.ndarray) -> np.ndarray:
        table = np.array(TABLE_COLOR_BGR, dtype=np.int16)
        diff = np.linalg.norm(frame.astype(np.int16) - table, axis=2)
        mask = (diff > 28).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def _classify(self, f: dict) -> tuple[str, float]:
        hue, sat, val = f["hue"], f["sat"], f["val"]
        circ, aspect, solidity = f["circularity"], f["aspect"], f["solidity"]
        b, g, r = f["mean_bgr"]

        scores: dict[str, float] = {label: 0.05 for label in (
            "apple", "orange", "banana", "grapes", "mug", "book", "bottle", "toy"
        )}

        # Fruits: saturated colors and organic shapes.
        if (hue <= 10 or hue >= 170) and sat > 80 and r > b + 40:
            scores["apple"] += 0.55 + 0.25 * circ
        if 8 <= hue <= 25 and sat > 90 and r > 150 and g > 80:
            scores["orange"] += 0.55 + 0.2 * circ
        if 22 <= hue <= 40 and sat > 70 and g > 140 and r > 150:
            scores["banana"] += 0.45 + 0.25 * (1.0 if aspect > 1.15 or circ < 0.55 else 0.4)
        if (hue >= 140 or (120 <= hue <= 170)) and sat > 40 and b > 70 and r > 60:
            scores["grapes"] += 0.5 + 0.15 * (1.0 - min(solidity, 1.0) + 0.4)

        # Distractors: cooler colors or man-made geometry.
        if 95 <= hue <= 130 and sat > 60 and b > r + 20:
            scores["mug"] += 0.6 + 0.15 * (1.0 if aspect < 1.4 else 0.5)
        if 40 <= hue <= 85 and sat > 40 and g > r and g > b:
            scores["book"] += 0.6 + 0.1 * (1.0 if circ < 0.7 else 0.4)
        if 80 <= hue <= 100 and sat > 50 and b > 100 and g > 100:
            scores["bottle"] += 0.55 + 0.15 * (1.0 if aspect < 0.85 else 0.5)
        if sat < 55 and 70 < val < 200:
            scores["toy"] += 0.55 + 0.1 * (1.0 if circ < 0.65 else 0.3)

        label = max(scores, key=scores.get)
        confidence = float(min(0.99, scores[label]))
        if confidence < 0.35:
            return "unknown", confidence
        return label, confidence
