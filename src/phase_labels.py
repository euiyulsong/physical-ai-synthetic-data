"""Derive 3 manipulation phases per frame from the SO-100 gripper action (dim 5).

0 = approach  : before the gripper closes on the cube
1 = transport : cube grasped (gripper ~closed on object), moving to the box
2 = release   : gripper re-opens to drop the cube (and after)
"""
import glob
import numpy as np
import pandas as pd

DATA = "/home/euiyul/data/svla_so100_pickplace"
OPEN_T = 10.0   # gripper opening threshold


def episode_phases(grip: np.ndarray) -> np.ndarray:
    """Relative thresholds: hold level differs per episode (5-9), so use peak/hold offsets."""
    n = len(grip)
    phase = np.zeros(n, dtype=np.int64)
    open_idx = int(np.argmax(grip > OPEN_T))
    if grip[open_idx] <= OPEN_T:
        raise ValueError("no opening found")
    peak_idx = open_idx + int(np.argmax(grip[open_idx:open_idx + 150]))
    peak = grip[peak_idx]
    below = np.where((np.arange(n) > peak_idx) & (grip < peak - 12.0))[0]
    if not len(below):
        raise ValueError("no grasp found")
    grasp = int(below[0])
    hold = float(np.median(grip[grasp:grasp + 20]))
    rel = np.where((np.arange(n) > grasp + 20) & (grip > hold + 4.0))[0]
    release = int(rel[0]) if len(rel) else n
    phase[grasp:release] = 1
    phase[release:] = 2
    return phase


def load_frames() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{DATA}/data/chunk-*/*.parquet"))])
    df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    out = []
    for ep, g in df.groupby("episode_index"):
        grip = np.stack(g["action"].values)[:, 5]
        ph = episode_phases(grip)
        g = g.assign(phase=ph)
        out.append(g)
    return pd.concat(out).reset_index(drop=True)


if __name__ == "__main__":
    df = load_frames()
    per = df.groupby("episode_index")["phase"].agg(lambda s: tuple(sorted(set(s))))
    print("episodes:", df.episode_index.nunique(), "frames:", len(df))
    print("phase sets across episodes:", per.value_counts().to_dict())
    print("phase frame counts:", df.phase.value_counts().sort_index().to_dict())
    print("frames per phase per episode (ep0):", df[df.episode_index == 0].phase.value_counts().sort_index().to_dict())
