"""Launcher for one seed of SAM Only + Mask OFF (CAM OFF, SAM ON, alpha = 0).
Same as launch_sam_only.py except scanet.run.SCANetCriterion is replaced at runtime by a subclass with alpha=0.0.
The `sa` head still receives ID and triplet gradients through the SAM graph; only mask supervision is removed.
Existing files are untouched. GPU is chosen by the caller through CUDA_VISIBLE_DEVICES."""
import argparse, hashlib, json, os, subprocess, sys, time
import torch
from .. import run as R, launch as L
from ..losses import SCANetCriterion
from .model_sam_only import SCANetSamOnly

VARIANT = "sam_only_nomask"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REQUIRED = ["scanet/model.py", "scanet/losses.py", "scanet/run.py", "scanet/launch.py",
            "scanet/ablation/model_sam_only.py", "scanet/ablation/launch_sam_only_nomask.py"]

class CriterionAlpha0(SCANetCriterion):
    def __init__(self, num_classes, margin=0.3, alpha=0.5, epsilon=0.1):
        assert alpha == 0.5 and margin == 0.3, f"run.py changed: margin={margin} alpha={alpha}"
        super().__init__(num_classes, margin, 0.0, epsilon)

def apply_variant():
    R.SCANet = SCANetSamOnly
    R.SCANetCriterion = CriterionAlpha0
    assert R.SCANet is SCANetSamOnly and R.SCANetCriterion is CriterionAlpha0, "variant swap failed"
    assert R.SCANetCriterion(751, 0.3, 0.5).alpha == 0.0, "alpha not 0"

def _g(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()

def _sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()

def _other_pids(seed):
    out = subprocess.run(["pgrep", "-f", f"scanet.ablation.launch_sam_only_nomask --seed {seed}( |$)"],
                         capture_output=True, text=True).stdout.split()
    return [p for p in out if int(p) != os.getpid()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=range(5))
    ap.add_argument("--out_root", default="/kaggle/working/runs_sam_only_nomask")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--ckpt_every", type=int, default=20)
    ap.add_argument("--deterministic", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        sys.exit("REFUSING: set CUDA_VISIBLE_DEVICES before launching")
    apply_variant()
    if _other_pids(a.seed):
        print("REFUSING: seed already running, pids", _other_pids(a.seed)); sys.exit(3)
    seed_dir = os.path.join(a.out_root, f"seed{a.seed}")
    p = L.plan(seed_dir)
    dev = {"visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "n": torch.cuda.device_count()}
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        dev.update(name=pr.name, uuid=str(getattr(pr, "uuid", "n/a")))
    from ..model import count_num_param
    nparam = count_num_param(R.SCANet(751, pretrained=False))
    alpha = R.SCANetCriterion(751, 0.3, 0.5).alpha
    print("VARIANT", VARIANT, "| model", R.SCANet.__name__, "| criterion", R.SCANetCriterion.__name__,
          "| alpha", alpha, "| params excl. classifier (M)", nparam, flush=True)
    print("PLAN", json.dumps(p), "| DEVICE", json.dumps(dev), flush=True)
    if p["state"] == "finished":
        print("seed already finished, refusing:", p["dir"]); sys.exit(2)
    if a.dry_run:
        print("DRY RUN: nothing created"); return
    os.makedirs(seed_dir, exist_ok=True)
    cfg = {"variant": VARIANT, "model_class": R.SCANet.__name__, "criterion_class": R.SCANetCriterion.__name__,
           "alpha": alpha, "params_M_excl_classifier": nparam,
           "seed": a.seed, "epochs": a.epochs, "ckpt_every": a.ckpt_every, "deterministic": bool(a.deterministic),
           "num_workers": a.num_workers, "plan": p, "device": dev, "torch": torch.__version__,
           "python": sys.version.split()[0],
           "branch": _g("rev-parse", "--abbrev-ref", "HEAD"), "git": _g("rev-parse", "HEAD"),
           "dirty_incl_untracked": bool(_g("status", "--porcelain")),
           "sha256": {f: _sha(f) for f in REQUIRED}, "started": time.ctime()}
    with open(os.path.join(seed_dir, f"attempt{p['attempt']}_config.json"), "x") as fh:
        json.dump(cfg, fh, indent=1)
    R.fit(p["out_dir"], seed=a.seed, max_epoch=a.epochs, ckpt_every=a.ckpt_every, resume=p["resume"],
          do_eval=True, deterministic=bool(a.deterministic), num_workers=a.num_workers)

if __name__ == "__main__":
    main()
