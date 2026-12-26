
import glob, hashlib, json, os, random, subprocess
import numpy as np, torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scanet.model import SCANet
from scanet.data import MASK_NAMES, build_test_transform

D = "/kaggle/input/datasets/jiniyatanjina/full-scanet-training-weights"
MKT = "/kaggle/input/datasets/jiniyatanjina/market1501/Market-1501-v15.09.15"
MASKS = "/kaggle/input/datasets/jiniyatanjina/mask-file"
OUT = "/kaggle/working/heatmaps_seed1"
PARTS, STAGES, SEED = ("head", "upper", "lower", "shoes"), ("IAT2", "IAT3"), 0
assert not os.path.exists(OUT), OUT + " already exists"

model = SCANet(751, pretrained=False)
ck = torch.load(D + "/model_ep60.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"], strict=True)
model.eval()
tf = build_test_transform()

def pick(split, n):
    by_pid = {}
    for p in sorted(glob.glob(f"{MKT}/{split}/*.jpg")):
        pid = int(os.path.basename(p).split("_")[0])
        if pid > 0:
            by_pid.setdefault(pid, []).append(p)
    rng = random.Random(SEED)
    return [rng.choice(by_pid[i]) for i in rng.sample(sorted(by_pid), n)]

def run(paths):
    imgs = [Image.open(p).convert("RGB") for p in paths]
    with torch.no_grad():
        out = model(torch.stack([tf(im) for im in imgs]))
    # A[stage] has shape (N, 4, h, w)
    A = [torch.cat([out[2 + k][s] for k in range(4)], 1) for s in range(2)]
    show = [np.array(im.resize((128, 256), Image.BICUBIC)) for im in imgs]
    return show, A

def overlay(ax, img, a):
    up = F.interpolate(a[None, None], size=(256, 128), mode="bilinear", align_corners=False)[0, 0]
    ax.imshow(img)
    return ax.imshow(up.numpy(), cmap="jet", vmin=0, vmax=1, alpha=0.5)

def save(fig, hm, name):
    fig.colorbar(hm, ax=fig.axes, shrink=0.3, label="attention (sigmoid)")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

q_paths, t_paths = pick("query", 12), pick("bounding_box_train", 8)
q_img, q_A = run(q_paths)
t_img, t_A = run(t_paths)
os.makedirs(OUT)

fig, ax = plt.subplots(len(q_paths), 9, figsize=(11, 2.4 * len(q_paths)))
for i, img in enumerate(q_img):
    ax[i, 0].imshow(img)
    for k, part in enumerate(PARTS):
        for s, stage in enumerate(STAGES):
            c = 1 + 2 * k + s
            hm = overlay(ax[i, c], img, q_A[s][i, k])
            if i == 0: ax[i, c].set_title(f"{part} {stage}", fontsize=8)
ax[0, 0].set_title("query", fontsize=8)
for a in ax.flat: a.axis("off")
save(fig, hm, "query_part_attention")

fig, ax = plt.subplots(len(t_paths), 13, figsize=(16, 2.4 * len(t_paths)))
for i, (img, p) in enumerate(zip(t_img, t_paths)):
    stem = os.path.splitext(os.path.basename(p))[0]
    ax[i, 0].imshow(img)
    for k, part in enumerate(PARTS):
        c = 1 + 3 * k
        gt = Image.open(f"{MASKS}/{stem}/{MASK_NAMES[k]}.png").convert("L").resize((128, 256), Image.BICUBIC)
        ax[i, c].imshow(np.array(gt), cmap="gray", vmin=0, vmax=255)
        for s, stage in enumerate(STAGES):
            hm = overlay(ax[i, c + 1 + s], img, t_A[s][i, k])
            if i == 0: ax[i, c + 1 + s].set_title(f"{part} {stage}", fontsize=8)
        if i == 0: ax[i, c].set_title(f"{part} SCHP", fontsize=8)
ax[0, 0].set_title("train", fontsize=8)
for a in ax.flat: a.axis("off")
save(fig, hm, "train_attention_vs_schp")

np.savez_compressed(f"{OUT}/raw_maps.npz",
    query_IAT2=q_A[0].numpy(), query_IAT3=q_A[1].numpy(),
    train_IAT2=t_A[0].numpy(), train_IAT3=t_A[1].numpy())
stats = {}
for s, stage in enumerate(STAGES):
    for k, part in enumerate(PARTS):
        a = q_A[s][:, k]
        stats[f"{part}_{stage}"] = [round(a.min().item(), 3), round(a.mean().item(), 3), round(a.max().item(), 3)]
        print(f"{part:6s} {stage} min/mean/max (12 query):", stats[f"{part}_{stage}"])
meta = {"checkpoint": D + "/model_ep60.pt",
        "sha256": hashlib.sha256(open(D + "/model_ep60.pt", "rb").read()).hexdigest(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "selection_seed": SEED, "query": [os.path.basename(p) for p in q_paths],
        "train": [os.path.basename(p) for p in t_paths], "query_stats": stats}
json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=2)
print("saved:", sorted(os.listdir(OUT)))
