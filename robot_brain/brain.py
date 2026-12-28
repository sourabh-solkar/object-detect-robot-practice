"""Robot brain: a finite-state controller that turns detections into actions.

States
------
scan     : choose the next unvisited object
navigate : drive to that object
inspect  : capture a camera frame and run object detection
decide   : fruit -> pick, otherwise skip
pick     : close gripper and drop the fruit in the basket
skip     : leave the object on the table
done     : mission complete
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import INSPECT_SECONDS, PICK_RADIUS, PICK_SECONDS, SKIP_SECONDS, TARGET_FRUITS
from robot_brain.detector import Detection, ObjectDetector
from robot_brain.robot import Robot
from robot_brain.world import World, WorldObject


@dataclass
class BrainLog:
    time: float
    state: str
    message: str


@dataclass
class RobotBrain:
    detector: ObjectDetector = field(default_factory=ObjectDetector)
    state: str = "scan"
    target: WorldObject | None = None
    last_frame: object | None = None
    last_detection: Detection | None = None
    timer: float = 0.0
    clock: float = 0.0
    logs: list[BrainLog] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        self.state = "scan"
        self.target = None
        self.last_frame = None
        self.last_detection = None
        self.timer = 0.0
        self.clock = 0.0
        self.logs.clear()
        self.decisions.clear()
        self._log("scan", "Brain online. Scanning table for objects.")

    def tick(self, robot: Robot, world: World, dt: float, camera_size: tuple[int, int]) -> None:
        self.clock += dt
        self.timer += dt

        if self.state == "scan":
            self._scan(world, robot)
        elif self.state == "navigate":
            self._navigate(robot, dt)
        elif self.state == "inspect":
            self._inspect(world, camera_size)
        elif self.state == "decide":
            self._decide()
        elif self.state == "pick":
            self._pick(robot)
        elif self.state == "skip":
            self._skip(robot)
        elif self.state == "done":
            return

    def _scan(self, world: World, robot: Robot) -> None:
        nxt = world.nearest(robot.x, robot.y)
        if nxt is None:
            self.state = "done"
            fruits = sum(1 for d in self.decisions if d["action"] == "pick")
            skips = sum(1 for d in self.decisions if d["action"] == "skip")
            self._log("done", f"Mission complete. Picked {fruits} fruits, skipped {skips} objects.")
            return
        self.target = nxt
        self.state = "navigate"
        self.timer = 0.0
        self._log("navigate", f"Moving to object #{nxt.object_id} at ({int(nxt.x)}, {int(nxt.y)}).")

    def _navigate(self, robot: Robot, dt: float) -> None:
        assert self.target is not None
        arrived = robot.move_toward(self.target.x, self.target.y + PICK_RADIUS, dt)
        if arrived or robot.distance_to(self.target.x, self.target.y) <= PICK_RADIUS + 8:
            robot.x, robot.y = self.target.x, self.target.y + PICK_RADIUS
            self.state = "inspect"
            self.timer = 0.0
            self._log("inspect", "In position. Capturing camera frame for object detection.")

    def _inspect(self, world: World, camera_size: tuple[int, int]) -> None:
        assert self.target is not None
        if self.last_frame is None:
            width, height = camera_size
            self.last_frame = world.render_camera_frame(self.target, width, height)
            self.last_detection = self.detector.detect(self.last_frame)
            det = self.last_detection
            self._log(
                "inspect",
                f"Vision: {det.label} ({det.confidence:.0%} confidence), fruit={det.is_fruit}.",
            )
        if self.timer >= INSPECT_SECONDS:
            self.state = "decide"
            self.timer = 0.0

    def _decide(self) -> None:
        det = self.last_detection
        assert self.target is not None and det is not None
        # The brain trusts vision, not the hidden world label.
        if det.is_fruit and det.label in TARGET_FRUITS:
            self.state = "pick"
            self._log("decide", f"Decision: PICK {det.label}. Target fruit detected.")
        else:
            self.state = "skip"
            self._log("decide", f"Decision: SKIP {det.label}. Not a target fruit.")
        self.timer = 0.0

    def _pick(self, robot: Robot) -> None:
        assert self.target is not None and self.last_detection is not None
        robot.gripper_closed = True
        robot.carrying = self.last_detection.label
        if self.timer >= PICK_SECONDS:
            self.target.picked = True
            self.target.visited = True
            robot.basket.append(self.last_detection.label)
            robot.carrying = None
            robot.gripper_closed = False
            self.decisions.append(self._decision_record("pick"))
            self._log("pick", f"Picked {self.last_detection.label}. Basket = {robot.basket}.")
            self._clear_target_and_scan()

    def _skip(self, robot: Robot) -> None:
        assert self.target is not None and self.last_detection is not None
        robot.gripper_closed = False
        if self.timer >= SKIP_SECONDS:
            self.target.skipped = True
            self.target.visited = True
            robot.skipped.append(self.last_detection.label)
            self.decisions.append(self._decision_record("skip"))
            self._log("skip", f"Skipped {self.last_detection.label}. Left on table.")
            self._clear_target_and_scan()

    def _clear_target_and_scan(self) -> None:
        self.target = None
        self.last_frame = None
        self.state = "scan"
        self.timer = 0.0

    def _decision_record(self, action: str) -> dict:
        assert self.target is not None and self.last_detection is not None
        return {
            "object_id": self.target.object_id,
            "true_kind": self.target.kind,
            "detected": self.last_detection.label,
            "confidence": round(self.last_detection.confidence, 3),
            "action": action,
            "correct": (
                (action == "pick" and self.target.kind in TARGET_FRUITS)
                or (action == "skip" and self.target.kind not in TARGET_FRUITS)
            ),
        }

    def _log(self, state: str, message: str) -> None:
        self.logs.append(BrainLog(self.clock, state, message))
        if len(self.logs) > 80:
            self.logs = self.logs[-80:]
