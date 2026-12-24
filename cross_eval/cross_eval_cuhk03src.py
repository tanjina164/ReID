"""Zero-shot evaluation of CUHK03-detected-trained SCANet checkpoints. No training, no fine-tuning."""
import argparse, glob, hashlib, json, os, re, subprocess
import torch
from scanet import data as D, evaluation as EV
from scanet.model import SCANet

IN = "/kaggle/input/datasets"
RUNS = "/kaggle/working/runs_cuhk03"
OUT = "/kaggle/working/cross_eval_cuhk03src"
MARKET = f"{IN}/jiniyatanjina/market1501/Market-1501-v15.09.15"
DUKE = f"{IN}/whurobin/dukemtmcreid"
CUHK = f"{IN}/priyanagda/cuhk03/archive"
COUNTS = {"market": (3368, 15913), "duke": (2228, 17661), "cuhk03_detected": (1400, 5332)}

def sha256(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def folder_items(d):
    out = []
    for p in sorted(glob.glob(f"{d}/*.jpg")):
        pid, cam = map(int, re.search(r"([-\d]+)_c(\d)", os.path.basename(p)).groups())
        if pid != -1:
            out.append((p, pid, cam - 1))
    return out

def load_items(name):
    if name in ("market", "duke"):
        root = MARKET if name == "market" else DUKE
        return folder_items(f"{root}/query"), folder_items(f"{root}/bounding_box_test")
    s = json.load(open(f"{CUHK}/splits_new_detected.json"))
    s = s[0] if isinstance(s, list) else s
    fix = lambda rows: [(f"{CUHK}/images_detected/" + p.replace("\\", "/").split("/")[-1], pid, cam)
                        for p, pid, cam in rows]
    return fix(s["query"]), fix(s["gallery"])

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=list(COUNTS))
ap.add_argument("--seed", required=True, type=int, choices=[0, 1])
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
out = f"{OUT}/seed{a.seed}_{a.dataset}.json"
assert not os.path.exists(out), f"{out} already exists"

W = f"{RUNS}/seed{a.seed}/attempt1/ckpt_epoch60.pt"
train_config = json.load(open(f"{RUNS}/seed{a.seed}/attempt1_config.json"))
q, g = load_items(a.dataset)
assert (len(q), len(g)) == COUNTS[a.dataset], (len(q), len(g))
assert all(os.path.exists(p) for p, _, _ in q + g), "missing image"

sd = torch.load(W, map_location="cpu", weights_only=False)["model"]
assert sd["classifier.weight"].shape[0] == 767, "not a CUHK03 767-class checkpoint"
model = SCANet(767, pretrained=False)
model.load_state_dict(sd, strict=True)
model.cuda().eval()

tf = D.build_test_transform()
mk = lambda it: torch.utils.data.DataLoader(D.ReIDEvalDataset(it, tf), batch_size=64,
                                            shuffle=False, num_workers=4)
qf, qp, qc = EV.extract_features(model, mk(q))
gf, gp, gc = EV.extract_features(model, mk(g))
res = EV.evaluate_features(qf, gf, qp, gp, qc, gc, rerank=True)

for mode in res:
    res[mode]["cmc"] = res[mode]["cmc"].tolist()
    print(a.dataset, a.seed, mode, {k: round(100 * v, 2) for k, v in res[mode].items() if k != "cmc"})
git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
json.dump({"dataset": a.dataset, "train": "cuhk03_detected", "seed": a.seed, "weights_sha256": sha256(W),
           "script_sha256": sha256(__file__), "eval_git": git, "train_config": train_config,
           "torch": torch.__version__, "n_query": len(q), "n_gallery": len(g), "metrics": res},
          open(out, "x"), indent=1)
print("saved", out)
