"""Launcher/phase test for SAM Only. Usage: python tests/test_sam_only_launch.py [--slow]
Fast part: no GPU training. --slow adds fresh-vs-resume bitwise test (3 short epochs of real training, GPU)."""
import os, sys, subprocess, tempfile, json, shutil, time
from unittest import mock
sys.path.insert(0, os.getcwd())
RES = []
def chk(c, m): RES.append(bool(c)); print("PASS" if c else "FAIL", "|", m, flush=True)
def sh(args, **kw): return subprocess.run(args, capture_output=True, text=True, **kw)
L = [sys.executable, "-m", "scanet.ablation.launch_sam_only"]
PH = [sys.executable, "-m", "scanet.ablation.phase_sam_only"]
RUNS = "/kaggle/working/runs_sam_only"
pre = os.path.exists(RUNS)

# 1. launcher --dry_run creates nothing
tmp = tempfile.mkdtemp(); out = os.path.join(tmp, "nonexistent_root")
r = sh(L + ["--seed", "0", "--out_root", out, "--dry_run"])
chk(r.returncode == 0 and "DRY RUN: nothing created" in r.stdout and not os.path.exists(out), "launcher --dry_run: rc 0, no dir created")
chk("SCANetSamOnly" in r.stdout and "26.1489" in r.stdout, "launcher prints model class SCANetSamOnly and params ~26.1489 M")
# 2. invalid seed
r = sh(L + ["--seed", "5", "--out_root", out, "--dry_run"]); chk(r.returncode == 2 and not os.path.exists(out), "launcher seed 5 refused (rc 2)")
# 3. finished seed refused
fo = os.path.join(tmp, "fin"); os.makedirs(os.path.join(fo, "seed1", "attempt1")); open(os.path.join(fo, "seed1", "attempt1", "result.json"), "w").write("{}")
r = sh(L + ["--seed", "1", "--out_root", fo]); chk(r.returncode == 2 and "refusing" in r.stdout, "launcher on finished seed refused (rc 2)")
# 4. already-running seed refused (dummy process whose cmdline matches the pgrep pattern)
d3 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "scanet.ablation.launch_sam_only --seed 3 --out_root X"])
d4 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "scanet.ablation.launch_sam_only --seed 4 --out_root X"])
time.sleep(1)
try:
    r = sh(L + ["--seed", "3", "--out_root", os.path.join(tmp, "o3")]); chk(r.returncode == 3 and "already running" in r.stdout, "launcher on running seed refused (rc 3)")
    r = sh(PH + ["start", "--seeds", "3", "--dry_run"]); chk(r.returncode != 0 and "already running" in (r.stderr + r.stdout) or "REFUSING" in (r.stderr + r.stdout), "phase start on running seed refused: " + (r.stderr + r.stdout).strip()[-80:])
    r = sh(PH + ["start", "--seeds", "0", "--dry_run"]); chk(r.returncode != 0 and "2 running + 1 new > 2" in (r.stderr + r.stdout), "phase concurrency cap (2 running + 1 new) refused")
finally:
    d3.kill(); d4.kill()
# 5. phase refusals
r = sh(PH + ["start", "--seeds", "1", "1", "--dry_run"]); chk(r.returncode != 0 and "unique" in (r.stderr + r.stdout), "phase duplicate seeds refused")
r = sh(PH + ["start", "--seeds", "7", "--dry_run"]); chk(r.returncode != 0 and "0..4" in (r.stderr + r.stdout), "phase seed 7 refused")
# 6. phase dry-run creates nothing
r = sh(PH + ["start", "--seeds", "0", "1", "--dry_run"]); chk(r.returncode == 0 and "DRY RUN seed 0" in r.stdout and "DRY RUN seed 1" in r.stdout and os.path.exists(RUNS) == pre, "phase --dry_run: rc 0, RUNS dir not created: " + r.stdout.strip().replace("\n", " ; ")[:160])
# 7. busy / claimed GPU logic (in-process, mocked nvidia-smi + running)
import scanet.ablation.phase_sam_only as ps
with mock.patch.object(ps.P, "_sh", return_value="0, 8000\n1, 200"), mock.patch.object(ps, "_running", return_value=[]):
    chk(ps._free_gpus() == ["1"], "busy GPU 0 (8000 MiB) excluded, free = ['1']")
with mock.patch.object(ps.P, "_sh", return_value="0, 200\n1, 200"), mock.patch.object(ps, "_running", side_effect=lambda s: ["99"] if s == 4 else []), mock.patch.object(ps, "_gpu_env", return_value="1"):
    chk(ps._free_gpus() == ["0"], "GPU claimed by running seed excluded, free = ['0']")
with mock.patch.object(ps.P, "_sh", return_value="0, 8000\n1, 9000"), mock.patch.object(ps, "_running", return_value=[]):
    try: ps.start([0], 60, 20, True); chk(False, "start with no free GPU should exit")
    except SystemExit as e: chk("free GPUs" in str(e), "start with no free GPU refused: " + str(e))

# 8. slow: fresh vs resume
if "--slow" in sys.argv:
    import torch
    from scanet import run as R
    from scanet.ablation.model_sam_only import SCANetSamOnly
    R.SCANet = SCANetSamOnly
    base = "/kaggle/working/samonly_resume_test"; assert not os.path.exists(base), "REFUSING: test dir exists"
    A = R.fit(base + "/A", seed=0, max_epoch=2, ckpt_every=1, do_eval=False, deterministic=True)
    B = R.fit(base + "/B", seed=0, max_epoch=2, ckpt_every=1, resume=base + "/A/ckpt_epoch1.pt", do_eval=False, deterministic=True)
    ca = torch.load(base + "/A/ckpt_epoch2.pt", map_location="cpu", weights_only=False)["model"]
    cb = torch.load(base + "/B/ckpt_epoch2.pt", map_location="cpu", weights_only=False)["model"]
    same = [k for k in ca if torch.equal(ca[k], cb[k])]
    chk(set(ca) == set(cb) and len(same) == len(ca), f"fresh vs resume epoch-2 weights bitwise equal: {len(same)}/{len(ca)} tensors")
    la, lb = A["log"][-1], B["log"][-1]
    chk(all(la[k] == lb[k] for k in ("xent", "tri", "mask", "acc")), f"epoch-2 train metrics equal: A={ {k: la[k] for k in ('xent','tri','mask','acc')} } B={ {k: lb[k] for k in ('xent','tri','mask','acc')} }")
    chk(B["resumed_from_epoch"] == 1, "resume started from epoch 1")
shutil.rmtree(tmp, ignore_errors=True)
print("SUMMARY:", "ALL PASS" if all(RES) else "FAILED", f"({sum(RES)}/{len(RES)})" + ("" if "--slow" in sys.argv else " [fast part only, resume test NOT run]"))
sys.exit(0 if all(RES) else 1)
