"""Robot mission configuration.

Change TARGET_FRUITS to teach the brain which objects to pick.
Everything else detected on the table is skipped.
"""

# Objects the robot is allowed to pick.
TARGET_FRUITS = ("apple", "orange", "banana", "grapes")

# Full label set the vision model can emit.
KNOWN_LABELS = TARGET_FRUITS + ("mug", "book", "bottle", "toy")

# Simulation timing (seconds spent in each visible brain state).
INSPECT_SECONDS = 1.1
PICK_SECONDS = 1.0
SKIP_SECONDS = 0.8

# Robot motion.
ROBOT_SPEED = 180.0  # pixels / second
PICK_RADIUS = 42.0

# Camera close-up size used by the detector.
CAMERA_WIDTH = 220
CAMERA_HEIGHT = 220
