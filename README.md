# Object Detection Robot Practice

A simulated fruit-picking robot. The robot moves around a table, looks at each object with an onboard camera, picks target fruits, and skips everything else.

The brain never reads the hidden world label. It only sees camera pixels, then decides **pick** or **skip**.

## What the robot does

1. Scan the table for the next unvisited object
2. Drive to that object
3. Capture a close-up camera frame
4. Detect and classify the object
5. Pick it if it is a target fruit, otherwise skip it
6. Repeat until the table is finished

Default target fruits: `apple`, `orange`, `banana`, `grapes`.

Distractors on the table: `mug`, `book`, `bottle`, `toy`.

## Requirements

- Python 3.10+
- Packages listed in `requirements.txt`

```bash
pip install -r requirements.txt
```

This machine already has the needed libraries (`numpy`, `opencv`, `pygame`, `Pillow`).

## Run

Interactive simulation:

```bash
python3 run.py
```

Headless mission report:

```bash
python3 run.py --headless
```

GUI controls:

| Key | Action |
|---|---|
| `SPACE` | Pause / resume |
| `R` | Reset the mission |
| `ESC` | Quit |

The right panel shows the onboard camera, detected label, fruit yes/no, and the brain decision log.

## Configure the mission

Edit `config.py`.

```python
TARGET_FRUITS = ("apple", "orange", "banana", "grapes")
```

Change that tuple to retarget the robot. For example, `("apple",)` makes the robot pick only apples and skip every other object, including other fruits.

Other useful settings:

| Setting | Meaning |
|---|---|
| `INSPECT_SECONDS` | How long the robot looks at an object |
| `PICK_SECONDS` | How long the pick action is shown |
| `SKIP_SECONDS` | How long the skip action is shown |
| `ROBOT_SPEED` | Drive speed in pixels per second |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | Close-up camera frame size |

Table layout lives in `DEFAULT_LAYOUT` inside `robot_brain/world.py`.

## Project layout

```text
.
├── run.py                 # GUI and headless entry point
├── config.py              # Target fruits and timing
├── requirements.txt
├── robot_brain/
│   ├── world.py           # Table, objects, camera frames
│   ├── detector.py        # Vision: pixels -> label
│   ├── brain.py           # Decision state machine
│   ├── robot.py           # Pose, gripper, basket
│   ├── mission.py         # Ties world, robot, and brain together
│   └── renderer.py        # Pygame visualization
└── README.md
```

## Architecture

The robot follows the same loop used on a real machine:

```text
camera sensor -> detector -> brain decision -> robot action
```

| Module | Role |
|---|---|
| `World` | Simulated table. Renders a BGR camera close-up of one object. |
| `ObjectDetector` | Finds the object in the frame and returns a label, confidence, and `is_fruit`. |
| `RobotBrain` | Finite-state controller that turns detections into pick/skip actions. |
| `Robot` | Simulated mobile manipulator with a basket. |
| `Mission` | Steps the world, robot, and brain together. |
| `Renderer` | Draws the table, camera view, and decision log. |

The brain depends only on `detect(frame) -> Detection`. A later version can swap the OpenCV detector for YOLO or another trained model without changing the pick/skip logic.

## Brain states

| State | What happens |
|---|---|
| `scan` | Choose the nearest remaining object |
| `navigate` | Drive to that object |
| `inspect` | Capture a camera frame and run detection |
| `decide` | Fruit -> `pick`, otherwise `skip` |
| `pick` | Close the gripper and put the fruit in the basket |
| `skip` | Leave the object on the table |
| `done` | Mission complete |

## Vision

`ObjectDetector` is a classical computer-vision model:

1. Separate the object from the table background
2. Measure color, shape, and size
3. Score labels such as `apple`, `mug`, and `bottle`
4. Mark `is_fruit=True` only when the label is in `TARGET_FRUITS`

This is enough for the simulation. On a real robot, the camera is still the sensor, and a neural detector such as YOLO, SSD, or DETR would replace this class.

Other sensors and models a real fruit-picking robot might add:

| Sensor | Model examples | Use |
|---|---|---|
| RGB camera | YOLO, SSD, DETR | Detect and classify objects |
| Depth camera | RGB-D / 6D pose models | Estimate grasp distance and pose |
| Force / tactile | Grasp-success classifier | Confirm the fruit was picked |
| Lidar | PointNet, PointPillars | Map space and avoid obstacles |

## Headless report

`python3 run.py --headless` prints JSON with:

- `picked` — labels placed in the basket
- `skipped` — labels left on the table
- `decisions` — each object, detection, action, and whether it was correct
- `accuracy` — fraction of correct pick/skip decisions
- `success` — `true` only if every fruit was picked and every non-fruit was skipped

A correct default mission picks the fruits and skips the distractors.

## Notes

- Ground-truth object kinds exist only for scoring and drawing the table. The brain acts on detector output.
- Camera frames include light noise and blur so the detector is looking at pixels, not a perfect label.
- `.tmp/` is created at runtime for the GUI and should stay out of git.
