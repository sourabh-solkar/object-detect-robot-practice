#!/usr/bin/env python3
"""Run the fruit-picking robot simulation.

  python3 run.py              # interactive pygame window
  python3 run.py --headless   # run the full mission and print the brain report
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def run_headless() -> int:
    from robot_brain.mission import Mission

    mission = Mission()
    report = mission.run_until_done()
    print(json.dumps(report, indent=2))
    if not report["success"]:
        print("Mission failed: the brain picked a non-fruit or skipped a fruit.", file=sys.stderr)
        return 1
    print(
        f"Success: picked {report['picked']} | skipped {report['skipped']} | "
        f"accuracy {report['accuracy']:.0%}"
    )
    return 0


def run_gui() -> int:
    os.environ.setdefault("TMPDIR", os.path.join(os.path.dirname(__file__), ".tmp"))
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)

    import pygame

    from robot_brain.mission import Mission
    from robot_brain.renderer import Renderer

    mission = Mission()
    renderer = Renderer()
    paused = False
    running = True
    while running:
        dt = renderer.clock.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    mission.reset()
                    paused = False
        if not paused:
            mission.step(dt)
        renderer.draw(mission, paused)
    pygame.quit()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fruit-picking object detection robot")
    parser.add_argument("--headless", action="store_true", help="Run without a window")
    args = parser.parse_args()
    if args.headless:
        return run_headless()
    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
