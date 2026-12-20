"""Offline action-prediction evaluation for VLA policies on held-out episodes (35-49).

For each evaluation frame t (every 5th frame, only where the full 50-step future exists), the policy
sees top + wrist images, the joint state and the task text, and predicts an action chunk a_t..a_{t+49}.
Metrics compare the prediction with the ground-truth actions (dataset units, no denormalization error):
  first_step_mae  : |pred a_t - gt a_t|            (the "next action" the robot would execute)
  chunk_mae       : mean over 50 future steps
  per-dim MAE for the chunk
Baselines that need no model:
  copy_state      : predict a_t = s_t for every future step (how much motion is explained by the current pose)
  mean_action     : predict the training-set mean action (no information)

Usage: python vla_eval.py --policy <path or hub id> --name <result tag>
  --policy lerobot/smolvla_base  -> zero-shot (pretrained, no fine-tuning on this dataset)
  --policy work/vla/smolvla_real/checkpoints/last/pretrained_model -> fine-tuned on real episodes 0-34
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from common import RESULTS, ROOT, TEST_EPS, TRAIN_EPS

DATA = "/home/euiyul/data/svla_so100_pickplace"
CHUNK = 50
RENAME = {"observation.images.top": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}


def gt_table():
    """Per-row actions/states from the parquet files (row order == global dataset index)."""
    import glob
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{DATA}/data/chunk-*/*.parquet"))])
    df = df.sort_values("index").reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args()
    dev = args.device

    df = gt_table()
    A = np.stack(df["action"].values).astype(np.float64)
    S = np.stack(df["observation.state"].values).astype(np.float64)
    ep = df["episode_index"].values
    fi = df["frame_index"].values
    mean_train_action = A[np.isin(ep, TRAIN_EPS)].mean(0)

    # evaluation frames: held-out episodes, every `step` frames, full 50-step future inside the episode
    cand = []
    for e in TEST_EPS:
        rows = np.where(ep == e)[0]
        for k in range(0, len(rows) - CHUNK + 1, args.step):
            cand.append(rows[k])
    cand = np.array(cand)

    ds = LeRobotDataset("lerobot/svla_so100_pickplace", root=DATA, video_backend="pyav")
    policy = SmolVLAPolicy.from_pretrained(args.policy).to(dev).eval()
    # Same camera setup as training (camera3 = blank padded camera, see lerobot-train --policy.empty_cameras=1)
    policy.config.empty_cameras = 1
    if args.policy.startswith("lerobot/"):
        # Hub base model: its bundled normalization stats are for a different calibration (keys do not match
        # this dataset's "action"), so normalize with THIS dataset's stats, as fine-tuning does.
        pre, post = make_pre_post_processors(policy.config, pretrained_path=None, dataset_stats=ds.meta.stats,
                                             preprocessor_overrides={"device_processor": {"device": dev}})
    else:
        # Fine-tuned checkpoint: processors (incl. normalization stats) saved by lerobot-train
        pre, post = make_pre_post_processors(policy.config, pretrained_path=args.policy,
                                             preprocessor_overrides={"device_processor": {"device": dev}})

    pred_all, gt_all, st_all = [], [], []
    for n, g in enumerate(cand):
        item = ds[int(g)]
        obs = {}
        for k, v in item.items():
            if k in RENAME:
                obs[RENAME[k]] = v
            elif k in ("observation.state",):
                obs[k] = v
        obs["task"] = item["task"]
        batch = {kk: (vv.unsqueeze(0) if torch.is_tensor(vv) else [vv]) for kk, vv in obs.items()}
        with torch.no_grad():
            b = pre(batch)
            chunk = policy.predict_action_chunk(b)  # (1, CHUNK, A), normalized
            steps = []
            for t in range(CHUNK):
                a = post(chunk[:, t])
                steps.append(a.squeeze(0).float().cpu().numpy())
        pred_all.append(np.stack(steps))
        gt_all.append(A[g:g + CHUNK])
        st_all.append(S[g])
        if n % 200 == 0:
            print(f"{n}/{len(cand)}", flush=True)

    P = np.stack(pred_all).astype(np.float64)   # (N, CHUNK, 6)
    G = np.stack(gt_all)                         # (N, CHUNK, 6)
    St = np.stack(st_all)                        # (N, 6)

    def summarize(pred):
        err = np.abs(pred - G)
        return {
            "first_step_mae": float(err[:, 0].mean()),
            "first_step_mae_per_dim": err[:, 0].mean(0).round(3).tolist(),
            "chunk_mae": float(err.mean()),
            "chunk_mae_per_dim": err.mean((0, 1)).round(3).tolist(),
            "chunk_mse": float(((pred - G) ** 2).mean()),
        }

    res = {
        "name": args.name,
        "policy": args.policy,
        "n_eval_frames": int(len(cand)),
        "eval_episodes": TEST_EPS,
        "chunk_size": CHUNK,
        "units": "dataset action units (raw)",
        "model": summarize(P),
        "baseline_copy_state": summarize(np.repeat(St[:, None, :], CHUNK, 1)),
        "baseline_mean_action": summarize(np.broadcast_to(mean_train_action, G.shape)),
    }
    os.makedirs(RESULTS, exist_ok=True)
    out = f"{RESULTS}/vla_{args.name}.json"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
