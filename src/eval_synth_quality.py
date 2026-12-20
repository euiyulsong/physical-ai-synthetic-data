"""Experiment 1 quality metrics for the synthetic clips (vs real frames from the same scene distribution).

Metrics
  zs_phase_acc   : CLIP zero-shot phase accuracy (generic phase texts) on frames; higher = intended state visible
  prompt_margin  : CLIP sim(image, own paraphrase) - mean sim(image, other-phase paraphrases)
  nn_sim         : mean max cosine sim to the REAL train-episode frames (novelty/copying check; lower = more novel)
  temporal_sim   : mean cosine sim between consecutive kept frames (2 frames apart)
  motion         : mean |I_t - I_{t+2}| in [0,1] pixel units (how much the scene changes)
"""
import json

import numpy as np
import pandas as pd
import open_clip
import torch
from PIL import Image

from common import PHASE_NAMES, PROMPTS, RESULTS, TRAIN_EPS, WORK
from phase_labels import load_frames

DEV = "cuda"
GENERIC = {0: "a photo of a robot arm reaching toward a cube on a table",
           1: "a photo of a robot arm holding a cube in its gripper",
           2: "a photo of a robot arm releasing a cube into a box"}


@torch.no_grad()
def embed_images(model, pre, imgs):
    out = []
    for i in range(0, len(imgs), 64):
        x = torch.stack([pre(Image.fromarray(a)) for a in imgs[i:i + 64]]).to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            e = model.encode_image(x)
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_text(model, tok, texts):
    e = model.encode_text(tok(texts).to(DEV))
    return torch.nn.functional.normalize(e.float(), dim=-1).cpu()


def main():
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(DEV).eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    man = pd.read_csv(f"{WORK}/synth/manifest.csv")
    man_imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in man.path])  # 480x640
    print("synthetic frames:", len(man), "clips:", man["clip"].nunique(), flush=True)

    # real reference frames: sample from TRAIN episodes at full cache res (240x320) for CLIP/NN; same count per phase
    df = load_frames()
    cache = np.load(f"{WORK}/top_240x320.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    tr = df[df.episode_index.isin(TRAIN_EPS)]
    real_idx = []
    for c in range(3):
        cand = tr.index[tr.phase == c].to_numpy()
        real_idx += list(rng.choice(cand, size=300, replace=False))
    real_idx = np.array(sorted(real_idx))
    real_imgs = np.stack([cache[i] for i in real_idx])
    real_phase = df.phase.values[real_idx]

    # synthetic images resized to the cache resolution for a like-for-like comparison
    syn_imgs = np.stack([np.asarray(Image.fromarray(a).resize((320, 240), Image.BILINEAR)) for a in man_imgs])
    syn_phase = man.phase.values

    e_real = embed_images(model, pre, real_imgs)
    e_syn = embed_images(model, pre, syn_imgs)
    t_generic = embed_text(model, tok, [GENERIC[c] for c in range(3)])
    t_para = {c: embed_text(model, tok, PROMPTS[c]) for c in range(3)}

    def zs_acc(e, y):
        pred = (e @ t_generic.T).argmax(1).numpy()
        return float((pred == y).mean())

    def margin(e, y):
        vals = []
        for c in range(3):
            own = e[y == c] @ t_para[c].T                     # (n, 4)
            other = torch.cat([e[y == c] @ t_para[o].T for o in range(3) if o != c], 1)
            vals.append((own.mean(1) - other.mean(1)).numpy())
        return float(np.concatenate(vals).mean())

    sim_real_real = e_real @ e_real.T
    sim_syn_real = (e_syn @ e_real.T).max(1).values.numpy()
    # real-to-real NN (excluding self) as the reference novelty value
    sr = sim_real_real.clone()
    sr.fill_diagonal_(-1)
    nn_real = sr.max(1).values.numpy()

    # temporal consistency inside each synthetic clip (kept frames are 2 frames apart)
    tsim, motion_syn = [], []
    for k, g in man.groupby("clip"):
        idx = g.index.to_numpy()
        e = e_syn[idx]
        tsim += [float((e[i] @ e[i + 1])) for i in range(len(idx) - 1)]
        x = syn_imgs[idx].astype(np.float32) / 255
        motion_syn += [float(np.abs(x[i] - x[i + 1]).mean()) for i in range(len(idx) - 1)]
    # real reference: 10-frame windows (step 2) from TRAIN episodes
    tsim_r, motion_r = [], []
    for ep, g in tr.groupby("episode_index"):
        for s in range(0, len(g) - 20, 60):
            w = g.index.to_numpy()[s:s + 20:2]
            fr = np.stack([cache[i] for i in w]).astype(np.float32) / 255
            e = embed_images(model, pre, (fr * 255).astype(np.uint8))
            tsim_r += [float(e[i] @ e[i + 1]) for i in range(len(w) - 1)]
            motion_r += [float(np.abs(fr[i] - fr[i + 1]).mean()) for i in range(len(w) - 1)]

    res = {
        "n_synth": int(len(man)), "n_real_ref": int(len(real_idx)),
        "zs_phase_acc": {"synthetic": zs_acc(e_syn, syn_phase), "real": zs_acc(e_real, real_phase)},
        "prompt_margin": {"synthetic": margin(e_syn, syn_phase), "real": margin(e_real, real_phase)},
        "nn_sim_to_real_train": {"synthetic_mean": float(sim_syn_real.mean()), "real_mean_leave_one_out": float(nn_real.mean())},
        "temporal_sim": {"synthetic": float(np.mean(tsim)), "real": float(np.mean(tsim_r))},
        "motion_abs_diff": {"synthetic": float(np.mean(motion_syn)), "real": float(np.mean(motion_r))},
    }
    json.dump(res, open(f"{RESULTS}/exp1_quality.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
