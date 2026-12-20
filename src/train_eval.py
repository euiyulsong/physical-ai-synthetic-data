"""Experiment 2: train a phase classifier (physical-AI perception model) on real vs synthetic data, bs=1.

Configs (each with 3 seeds):
  real      : 1000 real train-episode frames (class-balanced)
  synth     : 1000 synthetic frames from the world model (labelled by intended phase)
  real+synth: the 1000 real + 1000 synthetic (2000 total)
Evaluation: real frames from held-out TEST_EPS only (every 5th frame).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score

from common import PHASE_NAMES, RESULTS, TEST_EPS, TRAIN_EPS, WORK
from phase_labels import load_frames

N_PER_SET = 1000
EPOCHS = int(os.environ.get("EPOCHS", 3))
LR = 1e-4
SEEDS = [0, 1, 2]
DEV = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(arr_uint8):  # (N,H,W,3) uint8 -> normalized float tensor (N,3,H,W)
    x = torch.from_numpy(np.ascontiguousarray(arr_uint8)).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def load_real(df, cache, eps, n=None, step=None, seed=0):
    sub = df[df.episode_index.isin(eps)]
    if step is not None:
        sub = sub[sub.index % step == 0]
    if n is not None:  # class-balanced sampling
        rng = np.random.default_rng(seed)
        per = [n // 3 + (1 if c < n % 3 else 0) for c in range(3)]
        idx = []
        for c in range(3):
            cand = sub.index[sub.phase == c].to_numpy()
            idx += list(rng.choice(cand, size=per[c], replace=False))
        sub = sub.loc[sorted(idx)]
    frames = np.stack([cache[i] for i in sub["index"].values])
    return frames, sub.phase.values


def load_synth():
    man = pd.read_csv(f"{WORK}/synth/manifest.csv")
    imgs = np.stack([np.asarray(Image.open(p).convert("RGB").resize((320, 240), Image.BILINEAR)) for p in man.path])
    return imgs, man.phase.values


def build_model():
    m = timm.create_model("resnet18", pretrained=True, num_classes=3)
    return m.to(DEV)


def freeze_bn(m):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(True)


def train(x, y, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build_model()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * len(x)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    m.train()
    freeze_bn(m)  # batch size 1: keep BN statistics frozen
    g = torch.Generator().manual_seed(seed)
    step = 0
    for ep in range(EPOCHS):
        perm = torch.randperm(len(x), generator=g)
        for i in perm.tolist():  # batch size 1
            xb = x[i:i + 1].to(DEV)
            yb = torch.tensor([y[i]], device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
    return m


@torch.no_grad()
def predict(m, x):
    m.eval()
    out = []
    for i in range(0, len(x), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(m(x[i:i + 64].to(DEV)).argmax(1).cpu())
    return torch.cat(out).numpy()


def metrics(y, p):
    return dict(acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
                per_class_recall=[float(((p == c) & (y == c)).sum() / max((y == c).sum(), 1)) for c in range(3)])


def main():
    df = load_frames()
    cache = np.load(f"{WORK}/top_240x320.npy", mmap_mode="r")
    real_x, real_y = load_real(df, cache, TRAIN_EPS, n=N_PER_SET, seed=0)
    syn_x, syn_y = load_synth()
    assert len(syn_x) == N_PER_SET, len(syn_x)
    test_x, test_y = load_real(df, cache, TEST_EPS, step=5)
    print("real train", np.bincount(real_y), "synth train", np.bincount(syn_y), "test", np.bincount(test_y), flush=True)

    sets = {
        "real": (real_x, real_y),
        "synth": (syn_x, syn_y),
        "real+synth": (np.concatenate([real_x, syn_x]), np.concatenate([real_y, syn_y])),
    }
    tx = to_tensor(test_x)
    results = []
    for name, (x, y) in sets.items():
        xt = to_tensor(x)
        for seed in SEEDS:
            t0 = time.time()
            m = train(xt, y, seed)
            pred = predict(m, tx)
            r = metrics(test_y, pred)
            r.update(config=name, seed=seed, n_train=len(x), train_sec=round(time.time() - t0, 1))
            results.append(r)
            print(f"{name:12s} seed {seed}: acc={r['acc']:.4f} macroF1={r['macro_f1']:.4f} ({r['train_sec']}s)", flush=True)
            del m, xt
            torch.cuda.empty_cache()
            xt = to_tensor(x)
    json.dump(results, open(f"{RESULTS}/exp2_results.json", "w"), indent=1)
    summ = pd.DataFrame(results).groupby("config").agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"), f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
        n_train=("n_train", "first")).reset_index()
    print(summ.to_string(), flush=True)
    summ.to_csv(f"{RESULTS}/exp2_summary.csv", index=False)


if __name__ == "__main__":
    main()
