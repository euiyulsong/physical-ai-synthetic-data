"""Zero-shot phase classification with CLIP (no training), on the SAME held-out test frames used by Experiment 2.

Zero-shot = the pretrained image-text model classifies frames by similarity to class text prompts only.
Evaluated on TEST_EPS (episodes 35-49, every 5th frame, n=1198) so numbers are directly comparable
with exp2 (supervised ResNet-18). Also reports the synthetic set (exp1 frames, intended-phase labels).

Prompt sets
  generic  : one prompt per phase (same as exp1 GENERIC)
  ensemble : 6 templates per phase, embeddings averaged (standard CLIP prompt-ensembling)
Baselines: chance (1/3) and majority class on the test set.
"""
import json

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import PHASE_NAMES, RESULTS, TEST_EPS, WORK
from phase_labels import load_frames

DEV = "cuda"
MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"

GENERIC = {
    0: ["a photo of a robot arm reaching toward a cube on a table"],
    1: ["a photo of a robot arm holding a cube in its gripper"],
    2: ["a photo of a robot arm releasing a cube into a box"],
}
ENSEMBLE = {
    0: [
        "a photo of a robot arm reaching toward a cube on a table",
        "a robot gripper open and approaching a cube",
        "a robot arm moving toward a small cube before grasping it",
        "a photo of a robotic arm with open fingers near a cube",
        "a robot arm about to pick up a cube from a table",
        "a top-down view of a robot arm reaching for a block",
    ],
    1: [
        "a photo of a robot arm holding a cube in its gripper",
        "a robot gripper grasping a cube while moving it",
        "a robot arm carrying a cube across a table",
        "a robotic arm transporting a block in its closed gripper",
        "a robot arm lifting a cube off the table",
        "a top-down view of a robot arm carrying a block",
    ],
    2: [
        "a photo of a robot arm releasing a cube into a box",
        "a robot gripper opening to drop a cube into a box",
        "a robot arm placing a cube inside a container",
        "a robotic arm letting go of a block above a box",
        "a robot arm after releasing the cube, gripper open over a box",
        "a top-down view of a robot arm dropping a block into a bin",
    ],
}


@torch.no_grad()
def embed_images(model, pre, imgs):
    out = []
    for i in range(0, len(imgs), 64):
        x = torch.stack([pre(Image.fromarray(np.asarray(a))) for a in imgs[i:i + 64]]).to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            e = model.encode_image(x)
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def class_text_embeddings(model, tok, prompts):
    """prompts: {class: [texts]} -> (3, D) normalized, averaging per-class template embeddings."""
    rows = []
    for c in range(3):
        e = model.encode_text(tok(prompts[c]).to(DEV)).float()
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        rows.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.stack(rows)


def score(e, t, y):
    pred = (e @ t.T).argmax(1).numpy()
    per_recall = [float(((pred == c) & (y == c)).sum() / max((y == c).sum(), 1)) for c in range(3)]
    return dict(
        acc=float(accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro", labels=[0, 1, 2])),
        balanced_acc=float(np.mean(per_recall)),
        per_class_recall=dict(zip(PHASE_NAMES, per_recall)),
        confusion_matrix=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        pred_distribution=np.bincount(pred, minlength=3).tolist(),
    )


def main():
    model, _, pre = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model = model.to(DEV).eval()
    tok = open_clip.get_tokenizer(MODEL)

    df = load_frames()
    cache = np.load(f"{WORK}/top_240x320.npy", mmap_mode="r")
    te = df[df.episode_index.isin(TEST_EPS)]
    te = te[te.index % 5 == 0]  # identical sampling to train_eval.py load_real(step=5)
    te_imgs = np.stack([cache[i] for i in te["index"].values])
    te_y = te.phase.values
    print("test frames:", len(te_y), "class counts:", np.bincount(te_y).tolist(), flush=True)

    man = pd.read_csv(f"{WORK}/synth/manifest.csv")
    syn_imgs = np.stack([np.asarray(Image.open(p).convert("RGB").resize((320, 240), Image.BILINEAR)) for p in man.path])
    syn_y = man.phase.values

    e_te = embed_images(model, pre, te_imgs)
    e_syn = embed_images(model, pre, syn_imgs)

    t_generic = class_text_embeddings(model, tok, GENERIC)
    t_ens = class_text_embeddings(model, tok, ENSEMBLE)

    counts = np.bincount(te_y, minlength=3)
    majority = int(counts.argmax())
    res = {
        "model": f"open_clip {MODEL} / {PRETRAINED}",
        "eval_set": "held-out episodes 35-49, every 5th frame (same as exp2)",
        "n_test": int(len(te_y)),
        "test_class_counts": dict(zip(PHASE_NAMES, counts.tolist())),
        "baselines_test": {
            "chance_acc": 1 / 3,
            "majority_class_acc": float(counts[majority] / counts.sum()),
            "majority_class": PHASE_NAMES[majority],
        },
        "zero_shot_real_test": {
            "generic_prompt": score(e_te, t_generic, te_y),
            "prompt_ensemble": score(e_te, t_ens, te_y),
        },
        "zero_shot_synthetic": {
            "n": int(len(syn_y)),
            "generic_prompt": score(e_syn, t_generic, syn_y),
            "prompt_ensemble": score(e_syn, t_ens, syn_y),
        },
        "reference_exp2_supervised_real_acc": 0.930,  # mean of 3 seeds, results/exp2_summary.csv
    }
    json.dump(res, open(f"{RESULTS}/zero_shot_results.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("zero_shot") or k == "baselines_test"}, indent=1))


if __name__ == "__main__":
    main()
