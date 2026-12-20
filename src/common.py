"""Shared config: data paths, episode split, phase prompts."""
import os

DATA = "/home/euiyul/data/svla_so100_pickplace"
ROOT = "/home/euiyul/physical-ai-synthetic-data"
WORK = os.path.join(ROOT, "work")          # large artifacts (not committed)
RESULTS = os.path.join(ROOT, "results")    # small artifacts committed to git
os.makedirs(WORK, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

TRAIN_EPS = list(range(0, 35))   # 35 episodes: sources for real train frames + world-model conditioning
TEST_EPS = list(range(35, 50))   # 15 held-out episodes: real evaluation only, never used for generation

PHASE_NAMES = ["approach", "transport", "release"]

# Prompt paraphrases per phase, describing the physical state the robot should show.
PROMPTS = {
    0: [
        "A robot arm with a gripper moves toward a cube on a table, the gripper is open and not yet holding the cube.",
        "The SO-100 robot arm reaches down toward the cube on the table with its gripper open.",
        "A robotic arm approaches a small cube on a tabletop with an open gripper, camera fixed.",
        "The robot gripper slowly moves toward the cube, fingers spread open, before grasping.",
    ],
    1: [
        "A robot arm holds a cube firmly in its gripper and carries it across the table.",
        "The SO-100 robot arm lifts the grasped cube and moves it toward a box.",
        "A robotic arm transports a cube in its closed gripper over the tabletop toward the box.",
        "The robot gripper keeps the cube grasped while the arm moves it through the workspace.",
    ],
    2: [
        "A robot arm opens its gripper and releases the cube into a box on the table.",
        "The SO-100 robot arm lowers the cube into the box and opens the gripper to drop it.",
        "A robotic arm places a cube inside a box and then pulls the gripper back.",
        "The robot gripper spreads open and lets go of the cube above the box.",
    ],
}
NEGATIVE_PROMPT = "blurry, distorted, low quality, static, extra limbs, text, watermark, jittery motion"
