
import sys, os, json, random, hashlib, subprocess
REPO = "/kaggle/working/ReID"
sys.path.insert(0, REPO)
sys.dont_write_bytecode = True
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from scanet.model import SCANet
from scanet.data import process_dir, build_test_transform, ReIDEvalDataset
from scanet import evaluation as EV

CKPT_DIR = "/kaggle/input/datasets/jiniyatanjina/full-scanet-training-weights"
CKPT = CKPT_DIR + "/model_ep60.pt"
REF = CKPT_DIR + "/runs_full_rerun_env2/seed1/attempt1/result.json"
ROOT = "/kaggle/input/datasets/jiniyatanjina/market1501/Market-1501-v15.09.15"
OUT = "/kaggle/working/analysis/tsne_fail_seed1"
TOL = 0.001  # 0.1 percentage point
assert not os.path.exists(OUT), "OUT already exists: " + OUT

sha = hashlib.sha256(open(CKPT, "rb").read()).hexdigest()
assert sha == "c08b15111003c5029071a3bf0d525c769249efc7027d029613cd285ea5355fe3"
model = SCANet(751, pretrained=False)
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True)["model"], strict=True)
model.cuda().eval()

q = process_dir(ROOT + "/query")[0]
g = process_dir(ROOT + "/bounding_box_test")[0]
assert (len(q), len(g)) == (3368, 15913), (len(q), len(g))
tf = build_test_transform((256, 128))
def feats(items):
    dl = DataLoader(ReIDEvalDataset(items, tf), batch_size=128, shuffle=False, num_workers=4)
    with torch.no_grad():
        return EV.extract_features(model, dl, "cuda")
qf, qp, qc = feats(q)
gf, gp, gc = feats(g)

off = EV.cosine_distance(qf, gf).numpy()
qq = EV.cosine_distance(qf, qf).numpy()
gg = EV.cosine_distance(gf, gf).numpy()
on = EV.re_ranking(off, qq, gg, 20, 6, 0.3)
del qq, gg

ref = json.load(open(REF))["final_epoch_eval"]["metrics"]
got, ok = {}, True
for name, key, dm in [("rerank_OFF", "plain", off), ("rerank_ON", "rerank", on)]:
    cmc, mAP = EV.eval_market1501(dm, qp, gp, qc, gc, 50)
    got[name] = {"mAP": float(mAP), "R1": float(cmc[0])}
    for m in ("mAP", "R1"):
        d = got[name][m] - ref[key][m]
        ok &= abs(d) <= TOL
        print(f"{name} {m}: got {100*got[name][m]:.2f} ref {100*ref[key][m]:.2f} diff {100*d:+.3f}")
if not ok:
    sys.exit("REPRODUCTION FAILED: no figures made")
print("REPRODUCTION PASSED")
os.makedirs(OUT)

# t-SNE (features only, so re-ranking does not apply)
ids = sorted(random.Random(0).sample(sorted(set(qp.tolist())), 15))
qi, gi = np.where(np.isin(qp, ids))[0], np.where(np.isin(gp, ids))[0]
X = torch.nn.functional.normalize(torch.cat([qf[qi], gf[gi]]), dim=1).numpy()
Y = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(X)
lab = np.concatenate([qp[qi], gp[gi]])
isq = np.arange(len(lab)) < len(qi)
plt.figure(figsize=(8, 8))
for k, pid in enumerate(ids):
    c = plt.cm.tab20(k)
    a, b = (lab == pid) & ~isq, (lab == pid) & isq
    plt.scatter(Y[a, 0], Y[a, 1], s=18, color=c, label=str(pid))
    plt.scatter(Y[b, 0], Y[b, 1], s=60, color=c, marker="^", edgecolors="black")
plt.legend(title="ID (triangle = query)", fontsize=7, ncol=2)
plt.xticks([]); plt.yticks([])
for e in ("png", "pdf"):
    plt.savefig(f"{OUT}/tsne.{e}", dpi=300, bbox_inches="tight")
plt.close()

summary = {"git_head": subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip(),
           "torch": torch.__version__, "ckpt_sha256": sha, "metrics": got,
           "tsne_ids": [int(i) for i in ids], "failures": {}}

for name, dm in [("rerank_OFF", off), ("rerank_ON", on)]:
    fails = {}
    for i in range(len(q)):
        order = np.argsort(dm[i])
        order = order[~((gp[order] == qp[i]) & (gc[order] == qc[i]))]
        if gp[order[0]] != qp[i]:
            fails[i] = order[:5]
    print(f"{name}: Rank-1 failures {len(fails)}/{len(q)}")
    assert abs(len(fails) / len(q) - (1 - got[name]["R1"])) <= TOL
    pick = random.Random(0).sample(sorted(fails), min(8, len(fails)))
    fig, ax = plt.subplots(len(pick), 6, figsize=(9, 2.7 * len(pick)), squeeze=False)
    rows = []
    for r, i in enumerate(pick):
        cells = [(q[i][0], f"query {qp[i]} c{qc[i]+1}", "black")]
        cells += [(g[j][0], f"#{n+1} {gp[j]} c{gc[j]+1}", "green" if gp[j] == qp[i] else "red")
                  for n, j in enumerate(fails[i])]
        for a, (path, title, col) in zip(ax[r], cells):
            a.imshow(Image.open(path).convert("RGB"))
            a.set_title(title, fontsize=8, color=col)
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_color(col); s.set_linewidth(2.5)
        rows.append({"query": os.path.basename(q[i][0]),
                     "top5": [os.path.basename(g[j][0]) for j in fails[i]]})
    for e in ("png", "pdf"):
        fig.savefig(f"{OUT}/fail_{name}.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary["failures"][name] = {"count": len(fails), "shown": rows}

with open(OUT + "/summary.json", "x") as fh:
    json.dump(summary, fh, indent=1)
print("SAVED", sorted(os.listdir(OUT)))
