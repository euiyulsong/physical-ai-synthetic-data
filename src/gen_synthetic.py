"""Experiment 1: generate synthetic manipulation clips with a video world model (Wan2.2-TI2V-5B, image+text -> video).

For each clip k:
  - pick a real TRAIN-episode frame whose phase is p = k % 3 as the first frame (conditioning image)
  - prompt = a paraphrase of PROMPTS[p]
  - generate NUM_FRAMES frames; keep KEEP_IDX of them as synthetic samples labelled p
"""
import csv
import json
import os
import time

import av
import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import DATA, NEGATIVE_PROMPT, PROMPTS, RESULTS, TRAIN_EPS, WORK
from phase_labels import load_frames

MODEL = "/home/euiyul/models/Wan2.2-TI2V-5B-Diffusers"
VIDEO = f"{DATA}/videos/observation.images.top/chunk-000/file-000.mp4"
SYN = f"{WORK}/synth"
N_CLIPS = int(os.environ.get("N_CLIPS", 100))
NUM_FRAMES = 25                       # 4k+1 for the Wan VAE
KEEP_IDX = list(range(5, 25, 2))      # 10 synthetic frames per clip, skip the conditioning frame
H, W, STEPS, GUIDE = 480, 640, 30, 5.0
os.makedirs(SYN, exist_ok=True)


def choose_conditioning(df: pd.DataFrame):
    rng = np.random.default_rng(0)
    train = df[df.episode_index.isin(TRAIN_EPS)]
    plan = []
    for k in range(N_CLIPS):
        p = k % 3
        cand = train[train.phase == p]
        row = cand.iloc[int(rng.integers(len(cand)))]
        plan.append(dict(clip=k, phase=p, global_idx=int(row["index"]), episode=int(row.episode_index),
                         frame_in_ep=int(row.frame_index), prompt=PROMPTS[p][(k // 3) % len(PROMPTS[p])]))
    return plan


def decode_frames(wanted: set):
    out = {}
    c = av.open(VIDEO)
    for i, frame in enumerate(c.decode(video=0)):
        if i in wanted:
            out[i] = frame.to_image().resize((W, H), Image.BICUBIC)
        if len(out) == len(wanted):
            break
    return out


def main():
    df = load_frames()
    plan = choose_conditioning(df)
    json.dump(plan, open(f"{SYN}/plan.json", "w"), indent=1)
    cond = decode_frames({p["global_idx"] for p in plan})

    from diffusers import WanImageToVideoPipeline
    from diffusers.utils import export_to_video
    pipe = WanImageToVideoPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)

    manifest_path = f"{SYN}/manifest.csv"
    done = set()
    if os.path.exists(manifest_path):
        done = set(pd.read_csv(manifest_path).clip.unique())
    fields = ["clip", "sample", "phase", "prompt", "cond_global_idx", "cond_episode", "cond_frame", "out_frame", "path"]
    mf = open(manifest_path, "a", newline="")
    wr = csv.DictWriter(mf, fieldnames=fields)
    if not done:
        wr.writeheader()

    for p in plan:
        k = p["clip"]
        if k in done:
            continue
        t0 = time.time()
        img = cond[p["global_idx"]]
        gen = torch.Generator("cuda").manual_seed(1000 + k)
        out = pipe(image=img, prompt=p["prompt"], negative_prompt=NEGATIVE_PROMPT, height=H, width=W,
                   num_frames=NUM_FRAMES, num_inference_steps=STEPS, guidance_scale=GUIDE, generator=gen).frames[0]
        frames = np.asarray(out)
        if frames.dtype != np.uint8:
            frames = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
        os.makedirs(f"{SYN}/clips", exist_ok=True)
        export_to_video(list(frames), f"{SYN}/clips/clip{k:03d}.mp4", fps=24)
        for j, fi in enumerate(KEEP_IDX):
            path = f"{SYN}/frames/clip{k:03d}_f{fi:02d}.png"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            Image.fromarray(frames[fi]).save(path)
            wr.writerow(dict(clip=k, sample=j, phase=p["phase"], prompt=p["prompt"], cond_global_idx=p["global_idx"],
                             cond_episode=p["episode"], cond_frame=p["frame_in_ep"], out_frame=fi, path=path))
        mf.flush()
        print(f"clip {k:03d} phase {p['phase']} {time.time()-t0:.1f}s frames={frames.shape}", flush=True)
    mf.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
