"""Mission runner used by both the GUI and the headless evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import CAMERA_HEIGHT, CAMERA_WIDTH
from robot_brain.brain import RobotBrain
from robot_brain.robot import Robot
from robot_brain.world import World


@dataclass
class Mission:
    world: World = field(default_factory=World.default)
    robot: Robot = field(default_factory=Robot)
    brain: RobotBrain = field(default_factory=RobotBrain)

    def __post_init__(self) -> None:
        self.brain.reset()

    def reset(self) -> None:
        self.world = World.default()
        self.robot = Robot()
        self.brain = RobotBrain()
        self.brain.reset()

    def step(self, dt: float) -> None:
        if self.brain.state != "done":
            self.brain.tick(self.robot, self.world, dt, (CAMERA_WIDTH, CAMERA_HEIGHT))

    def run_until_done(self, dt: float = 1 / 30, max_steps: int = 20000) -> dict:
        steps = 0
        while self.brain.state != "done" and steps < max_steps:
            self.step(dt)
            steps += 1
        return self.report(steps)

    def report(self, steps: int = 0) -> dict:
        decisions = self.brain.decisions
        correct = sum(1 for d in decisions if d["correct"])
        return {
            "state": self.brain.state,
            "steps": steps,
            "picked": list(self.robot.basket),
            "skipped": list(self.robot.skipped),
            "decisions": decisions,
            "accuracy": (correct / len(decisions)) if decisions else 0.0,
            "success": self.brain.state == "done" and decisions and all(d["correct"] for d in decisions),
        }
