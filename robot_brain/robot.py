"""Simulated mobile manipulator."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import ROBOT_SPEED


@dataclass
class Robot:
    x: float = 80.0
    y: float = 540.0
    heading: float = 0.0
    gripper_closed: bool = False
    carrying: str | None = None
    basket: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def distance_to(self, x: float, y: float) -> float:
        return ((self.x - x) ** 2 + (self.y - y) ** 2) ** 0.5

    def move_toward(self, x: float, y: float, dt: float) -> bool:
        """Drive toward a table pose. Returns True when the robot has arrived."""
        dx, dy = x - self.x, y - self.y
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 1e-3:
            return True
        self.heading = float(__import__("math").atan2(dy, dx))
        step = min(dist, ROBOT_SPEED * dt)
        self.x += dx / dist * step
        self.y += dy / dist * step
        return dist <= step + 1.0
