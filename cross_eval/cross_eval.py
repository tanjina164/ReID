"""Zero-shot evaluation of a Market-1501-trained SCANet checkpoint. No training, no fine-tuning."""
import argparse, glob, hashlib, json, os, re, subprocess
import torch
from scanet import data as D, evaluation as EV
from scanet.model import SCANet

IN = "/kaggle/input/datasets"
W = f"{IN}/jiniyatanjina/full-scanet-training-weights/model_ep60.pt"
SHA = "c08b15111003c5029071a3bf0d525c769249efc7027d029613cd285ea5355fe3"
MARKET = f"{IN}/jiniyatanjina/market1501/Market-1501-v15.09.15"
DUKE = f"{IN}/whurobin/dukemtmcreid"
CUHK = f"{IN}/priyanagda/cuhk03/archive"
COUNTS = {"market": (3368, 15913), "duke": (2228, 17661),
          "cuhk03_detected": (1400, 5332), "cuhk03_labeled": (1400, 5328)}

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
    v = name.split("_")[1]
    s = json.load(open(f"{CUHK}/splits_new_{v}.json"))
    s = s[0] if isinstance(s, list) else s
    fix = lambda rows: [(f"{CUHK}/images_{v}/" + p.replace("\\", "/").split("/")[-1], pid, cam)
                        for p, pid, cam in rows]
    return fix(s["query"]), fix(s["gallery"])

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=list(COUNTS))
name = ap.parse_args().dataset
out = f"/kaggle/working/cross_eval/seed1_{name}.json"
assert not os.path.exists(out), f"{out} already exists"

assert hashlib.sha256(open(W, "rb").read()).hexdigest() == SHA, "checkpoint hash mismatch"
q, g = load_items(name)
assert (len(q), len(g)) == COUNTS[name], (len(q), len(g))
assert all(os.path.exists(p) for p, _, _ in q + g), "missing image"

sd = torch.load(W, map_location="cpu", weights_only=False)["model"]
model = SCANet(sd["classifier.weight"].shape[0], pretrained=False)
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
    print(name, mode, {k: round(100 * v, 2) for k, v in res[mode].items() if k != "cmc"})
git = subprocess.check_output(["git", "-C", "/kaggle/working/ReID", "rev-parse", "HEAD"], text=True).strip()
json.dump({"dataset": name, "train": "market1501", "seed": 1, "weights_sha256": SHA, "eval_git": git,
           "torch": torch.__version__, "n_query": len(q), "n_gallery": len(g), "metrics": res},
          open(out, "x"), indent=1)
print("saved", out)
