"""Pygame visualization of the table, robot, camera, and brain log."""

from __future__ import annotations

import math

import numpy as np
import pygame

from robot_brain.mission import Mission
from robot_brain.world import TABLE_COLOR_RGB, WorldObject


WIDTH, HEIGHT = 1280, 800
TABLE_RECT = pygame.Rect(24, 24, 960, 620)

def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else current + " " + word
        if len(trial) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


KIND_COLORS = {
    "apple": (210, 40, 40),
    "orange": (240, 140, 30),
    "banana": (240, 210, 40),
    "grapes": (120, 40, 150),
    "mug": (40, 90, 200),
    "book": (70, 140, 90),
    "bottle": (40, 180, 190),
    "toy": (160, 160, 170),
}


class Renderer:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Object Detection Robot Brain — Fruit Picker")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.font = pygame.font.SysFont("DejaVu Sans", 18)
        self.small = pygame.font.SysFont("DejaVu Sans", 14)
        self.big = pygame.font.SysFont("DejaVu Sans", 26, bold=True)
        self.clock = pygame.time.Clock()

    def draw(self, mission: Mission, paused: bool) -> None:
        self.screen.fill((18, 22, 28))
        self._draw_table(mission)
        self._draw_side_panel(mission, paused)
        pygame.display.flip()

    def _draw_table(self, mission: Mission) -> None:
        pygame.draw.rect(self.screen, TABLE_COLOR_RGB, TABLE_RECT, border_radius=12)
        pygame.draw.rect(self.screen, (90, 64, 40), TABLE_RECT, 4, border_radius=12)

        for obj in mission.world.objects:
            self._draw_world_object(obj, mission)

        self._draw_robot(mission)
        title = self.big.render("Table camera / workspace", True, (245, 236, 220))
        self.screen.blit(title, (36, 652))
        hint = self.small.render("SPACE pause   R reset   ESC quit", True, (180, 180, 180))
        self.screen.blit(hint, (36, 760))

    def _draw_world_object(self, obj: WorldObject, mission: Mission) -> None:
        x = TABLE_RECT.x + int(obj.x)
        y = TABLE_RECT.y + int(obj.y)
        color = KIND_COLORS.get(obj.kind, (90, 90, 90))
        if obj.picked:
            pygame.draw.circle(self.screen, (70, 90, 70), (x, y), int(obj.radius), 2)
            label = self.small.render("picked", True, (40, 80, 40))
            self.screen.blit(label, (x - 18, y - 8))
            return

        if obj.kind == "banana":
            pygame.draw.ellipse(self.screen, color, (x - 34, y - 14, 68, 28))
        elif obj.kind == "book":
            pygame.draw.rect(self.screen, color, (x - 28, y - 22, 56, 44), border_radius=3)
        elif obj.kind == "bottle":
            pygame.draw.rect(self.screen, color, (x - 12, y - 28, 24, 56), border_radius=6)
        elif obj.kind == "mug":
            pygame.draw.rect(self.screen, color, (x - 20, y - 18, 36, 40), border_radius=4)
            pygame.draw.circle(self.screen, color, (x + 20, y + 2), 10, 3)
        elif obj.kind == "toy":
            pygame.draw.rect(self.screen, color, (x - 26, y - 10, 52, 22), border_radius=4)
            pygame.draw.circle(self.screen, (40, 40, 40), (x - 14, y + 14), 7)
            pygame.draw.circle(self.screen, (40, 40, 40), (x + 14, y + 14), 7)
        elif obj.kind == "grapes":
            for dx, dy in ((0, -10), (-10, 0), (10, 0), (-6, 10), (6, 10), (0, 2)):
                pygame.draw.circle(self.screen, color, (x + dx, y + dy), 8)
        else:
            pygame.draw.circle(self.screen, color, (x, y), int(obj.radius))

        tag = obj.kind if obj.visited else "?"
        text = self.small.render(tag, True, (30, 24, 18))
        self.screen.blit(text, (x - text.get_width() // 2, y + int(obj.radius) + 4))

        if mission.brain.target and mission.brain.target.object_id == obj.object_id:
            pygame.draw.circle(self.screen, (255, 230, 80), (x, y), int(obj.radius) + 10, 2)

        if obj.skipped:
            skip = self.small.render("SKIP", True, (120, 40, 40))
            self.screen.blit(skip, (x - 16, y - int(obj.radius) - 18))

    def _draw_robot(self, mission: Mission) -> None:
        robot = mission.robot
        x = TABLE_RECT.x + int(robot.x)
        y = TABLE_RECT.y + int(robot.y)
        pygame.draw.circle(self.screen, (30, 30, 36), (x, y), 22)
        pygame.draw.circle(self.screen, (80, 200, 255), (x, y), 22, 3)
        hx = x + int(math.cos(robot.heading) * 26)
        hy = y + int(math.sin(robot.heading) * 26)
        pygame.draw.line(self.screen, (255, 255, 255), (x, y), (hx, hy), 3)
        if robot.carrying:
            pygame.draw.circle(self.screen, KIND_COLORS.get(robot.carrying, (255, 255, 255)), (x, y - 28), 10)

        basket = self.small.render("Basket: " + (", ".join(robot.basket) or "empty"), True, (245, 236, 220))
        self.screen.blit(basket, (36, 688))
        skipped = self.small.render("Skipped: " + (", ".join(robot.skipped) or "none"), True, (245, 236, 220))
        self.screen.blit(skipped, (36, 712))

    def _draw_side_panel(self, mission: Mission, paused: bool) -> None:
        panel = pygame.Rect(1004, 24, 252, 752)
        pygame.draw.rect(self.screen, (28, 34, 44), panel, border_radius=12)

        state = mission.brain.state.upper()
        state_color = {
            "SCAN": (180, 180, 180),
            "NAVIGATE": (80, 200, 255),
            "INSPECT": (255, 210, 80),
            "DECIDE": (255, 170, 70),
            "PICK": (80, 220, 120),
            "SKIP": (230, 90, 90),
            "DONE": (120, 220, 160),
        }.get(state, (220, 220, 220))
        self.screen.blit(self.big.render("ROBOT BRAIN", True, (240, 240, 240)), (1020, 40))
        self.screen.blit(self.font.render(f"State: {state}", True, state_color), (1020, 78))
        if paused:
            self.screen.blit(self.font.render("PAUSED", True, (255, 210, 80)), (1020, 104))

        cam_rect = pygame.Rect(1020, 136, 220, 220)
        pygame.draw.rect(self.screen, (12, 12, 16), cam_rect)
        frame = mission.brain.last_frame
        if isinstance(frame, np.ndarray):
            rgb = frame[:, :, ::-1]
            surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
            self.screen.blit(surf, cam_rect.topleft)
            det = mission.brain.last_detection
            if det and det.bbox[2] > 0:
                x, y, w, h = det.bbox
                color = (80, 220, 120) if det.is_fruit else (230, 90, 90)
                pygame.draw.rect(self.screen, color, (cam_rect.x + x, cam_rect.y + y, w, h), 2)
        self.screen.blit(self.small.render("Onboard camera + detection", True, (190, 190, 190)), (1020, 360))

        det = mission.brain.last_detection
        y = 386
        lines = [
            f"Label: {det.label if det else '-'}",
            f"Conf: {det.confidence:.0%}" if det else "Conf: -",
            f"Fruit?: {det.is_fruit if det else '-'}",
            f"Target fruits:",
            "apple orange banana grapes",
        ]
        for line in lines:
            self.screen.blit(self.small.render(line, True, (220, 220, 220)), (1020, y))
            y += 20

        y = 500
        self.screen.blit(self.font.render("Decision log", True, (240, 240, 240)), (1020, y))
        y += 26
        for entry in mission.brain.logs[-8:]:
            for line in _wrap(entry.message, 28):
                if y > 750:
                    break
                self.screen.blit(self.small.render(line, True, (180, 190, 200)), (1020, y))
                y += 16
