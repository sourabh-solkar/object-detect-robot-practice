"""Simulated table world with fruits and distractor objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


TABLE_COLOR_BGR = (108, 154, 196)  # wood tone used by the camera renderer
TABLE_COLOR_RGB = (196, 154, 108)


@dataclass
class WorldObject:
    """One physical item sitting on the table."""

    object_id: int
    kind: str
    x: float
    y: float
    radius: float
    picked: bool = False
    skipped: bool = False
    visited: bool = False

    @property
    def available(self) -> bool:
        return not self.picked and not self.skipped


# kind, x, y, radius — mixed fruits and non-fruits so the brain must decide.
DEFAULT_LAYOUT = (
    ("apple", 210, 170, 28),
    ("mug", 390, 150, 30),
    ("banana", 560, 190, 34),
    ("book", 740, 160, 32),
    ("orange", 250, 340, 28),
    ("bottle", 430, 330, 30),
    ("grapes", 620, 350, 32),
    ("toy", 790, 340, 30),
    ("apple", 340, 500, 26),
    ("mug", 680, 500, 28),
)


@dataclass
class World:
    width: int = 960
    height: int = 620
    objects: list[WorldObject] = field(default_factory=list)

    @classmethod
    def default(cls) -> "World":
        world = cls()
        world.objects = [
            WorldObject(i, kind, x, y, radius)
            for i, (kind, x, y, radius) in enumerate(DEFAULT_LAYOUT)
        ]
        return world

    def remaining(self) -> list[WorldObject]:
        return [obj for obj in self.objects if obj.available]

    def fruits(self) -> Iterable[WorldObject]:
        from config import TARGET_FRUITS

        return [obj for obj in self.objects if obj.kind in TARGET_FRUITS]

    def nearest(self, x: float, y: float) -> WorldObject | None:
        remaining = self.remaining()
        if not remaining:
            return None
        return min(remaining, key=lambda obj: (obj.x - x) ** 2 + (obj.y - y) ** 2)

    def render_camera_frame(self, obj: WorldObject, width: int, height: int) -> np.ndarray:
        """Render a close-up BGR camera image of one table object.

        The detector never sees the ground-truth label. It only sees pixels.
        """
        import cv2

        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = TABLE_COLOR_BGR

        # Mild lighting noise so the vision stack is not looking at a perfect CAD render.
        noise = np.random.randint(-8, 9, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        cx, cy = width // 2, height // 2 + 6
        _draw_object_bgr(frame, obj.kind, cx, cy, int(obj.radius * 2.1))
        # Soft vignette like a cheap robot camera.
        yy, xx = np.ogrid[:height, :width]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        shade = np.clip(1.0 - (dist / (width * 0.95)) ** 2 * 0.18, 0.82, 1.0)
        frame = np.clip(frame.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
        cv2.GaussianBlur(frame, (3, 3), 0, dst=frame)
        return frame


def _draw_object_bgr(frame: np.ndarray, kind: str, cx: int, cy: int, size: int) -> None:
    import cv2

    if kind == "apple":
        cv2.circle(frame, (cx, cy), size, (40, 40, 210), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx - size // 3, cy - size // 3), size // 5, (70, 80, 235), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx + 4, cy - size - 2), (10, 6), 30, 0, 360, (40, 140, 50), -1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - size + 2), (cx + 2, cy - size - 10), (30, 70, 90), 2, cv2.LINE_AA)
    elif kind == "orange":
        cv2.circle(frame, (cx, cy), size, (30, 140, 240), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx - size // 3, cy - size // 4), size // 6, (50, 165, 250), -1, cv2.LINE_AA)
        for dx, dy in ((-8, 6), (10, -4), (4, 12), (-12, -8)):
            cv2.circle(frame, (cx + dx, cy + dy), 2, (20, 110, 210), -1, cv2.LINE_AA)
    elif kind == "banana":
        cv2.ellipse(frame, (cx, cy), (size + 10, size // 2), 25, 200, 20, (40, 210, 240), 14, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (size + 10, size // 2), 25, 210, 10, (30, 180, 210), 4, cv2.LINE_AA)
    elif kind == "grapes":
        offsets = ((0, -16), (-14, -4), (14, -4), (-8, 12), (8, 12), (0, 2), (-18, 14), (18, 14))
        for dx, dy in offsets:
            cv2.circle(frame, (cx + dx, cy + dy), 11, (150, 40, 120), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + dx - 3, cy + dy - 3), 3, (180, 80, 160), -1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 28), (cx + 8, cy - 42), (40, 120, 50), 2, cv2.LINE_AA)
    elif kind == "mug":
        cv2.rectangle(frame, (cx - size, cy - size + 6), (cx + size - 8, cy + size), (200, 90, 40), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx + size - 4, cy + 4), (16, 22), 0, 270, 90, (200, 90, 40), 6, cv2.LINE_AA)
        cv2.ellipse(frame, (cx - 4, cy - size + 8), (size - 6, 8), 0, 0, 360, (170, 70, 30), -1, cv2.LINE_AA)
    elif kind == "book":
        cv2.rectangle(frame, (cx - size - 4, cy - size + 4), (cx + size + 4, cy + size - 2), (70, 140, 90), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (cx - size + 4, cy - size + 10), (cx + size - 2, cy + size - 8), (90, 170, 110), -1, cv2.LINE_AA)
        for i in range(4):
            y = cy - 10 + i * 10
            cv2.line(frame, (cx - size + 12, y), (cx + size - 10, y), (50, 100, 60), 1, cv2.LINE_AA)
    elif kind == "bottle":
        cv2.rectangle(frame, (cx - 16, cy - 8), (cx + 16, cy + size + 8), (190, 180, 40), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (cx - 8, cy - size - 6), (cx + 8, cy - 6), (190, 180, 40), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (cx - 10, cy - size - 16), (cx + 10, cy - size - 4), (40, 40, 180), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (cx - 12, cy + 4), (cx + 12, cy + 18), (220, 220, 220), -1, cv2.LINE_AA)
    elif kind == "toy":
        cv2.rectangle(frame, (cx - size - 4, cy - 8), (cx + size + 4, cy + 16), (160, 160, 170), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (cx - 10, cy - 24), (cx + 18, cy - 6), (140, 140, 155), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx - size + 6, cy + 18), 9, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx + size - 6, cy + 18), 9, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx + 8, cy - 14), 4, (80, 200, 240), -1, cv2.LINE_AA)
    else:
        cv2.circle(frame, (cx, cy), size, (80, 80, 80), -1, cv2.LINE_AA)
