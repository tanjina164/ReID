"""Launcher for one seed of the Plain ResNet50 ablation (no CAM/SAM, no mask loss).
Same code path as scanet.launch (plan/resume/refuse-finished, authors' recipe, FP32); the ONLY changes are that
scanet.run.SCANet -> PlainR50 and scanet.run.SCANetCriterion -> PlainCriterion at runtime. scanet/*.py untouched.
Layout: <out_root>/seed<S>/attempt<N>/ ; default out_root = /kaggle/working/runs_plain_r50 ; default ckpt_every = 20."""
import argparse, hashlib, json, os, subprocess, sys, time
import torch
from .. import run as R, launch as L
from .model_plain import PlainR50, PlainCriterion

VARIANT = "plain_r50"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REQUIRED = ["scanet/model.py", "scanet/losses.py", "scanet/data.py", "scanet/train.py", "scanet/evaluation.py",
            "scanet/run.py", "scanet/launch.py", "scanet/phase.py",
            "scanet/ablation/model_plain.py", "scanet/ablation/launch_plain.py", "scanet/ablation/phase_plain.py"]

def _g(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()

def _sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()

def _other_pids(seed):
    out = subprocess.run(["pgrep", "-f", f"scanet.ablation.launch_plain --seed {seed} --out_root"],
                         capture_output=True, text=True).stdout.split()
    return [p for p in out if int(p) != os.getpid()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=range(5))
    ap.add_argument("--out_root", default="/kaggle/working/runs_plain_r50")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--ckpt_every", type=int, default=20)
    ap.add_argument("--deterministic", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    R.SCANet = PlainR50
    R.SCANetCriterion = PlainCriterion
    assert R.SCANet is PlainR50 and R.SCANetCriterion is PlainCriterion, "variant swap failed"
    if _other_pids(a.seed):
        print("REFUSING: seed already running, pids", _other_pids(a.seed)); sys.exit(3)
    seed_dir = os.path.join(a.out_root, f"seed{a.seed}")
    p = L.plan(seed_dir)
    dev = {"visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "n": torch.cuda.device_count()}
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        dev.update(name=pr.name, uuid=str(getattr(pr, "uuid", "n/a")))
    nparam = None
    try:
        from ..model import count_num_param
        nparam = count_num_param(R.SCANet(751, pretrained=False))
    except Exception as e:
        print("param count failed:", repr(e)[:100])
    print("VARIANT", VARIANT, "| model", R.SCANet.__name__, "| criterion", R.SCANetCriterion.__name__,
          "| params excl. classifier (M)", nparam, flush=True)
    print("PLAN", json.dumps(p), "| DEVICE", json.dumps(dev), flush=True)
    if p["state"] == "finished":
        print("seed already finished, refusing:", p["dir"]); sys.exit(2)
    if a.dry_run:
        print("DRY RUN: nothing created"); return
    os.makedirs(seed_dir, exist_ok=True)
    cfg = {"variant": VARIANT, "model_class": R.SCANet.__name__, "criterion_class": R.SCANetCriterion.__name__,
           "params_M_excl_classifier": nparam, "seed": a.seed, "epochs": a.epochs, "ckpt_every": a.ckpt_every,
           "deterministic": bool(a.deterministic), "num_workers": a.num_workers, "plan": p, "device": dev,
           "torch": torch.__version__, "python": sys.version.split()[0],
           "branch": _g("rev-parse", "--abbrev-ref", "HEAD"), "git": _g("rev-parse", "HEAD"),
           "dirty_incl_untracked": bool(_g("status", "--porcelain")),
           "sha256": {f: _sha(f) for f in REQUIRED}, "started": time.ctime()}
    with open(os.path.join(seed_dir, f"attempt{p['attempt']}_config.json"), "x") as fh:
        json.dump(cfg, fh, indent=1)
    R.fit(p["out_dir"], seed=a.seed, max_epoch=a.epochs, ckpt_every=a.ckpt_every, resume=p["resume"],
          do_eval=True, deterministic=bool(a.deterministic), num_workers=a.num_workers)

if __name__ == "__main__":
    main()
