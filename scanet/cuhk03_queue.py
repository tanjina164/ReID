"""Run CUHK03 seeds over GPUs, one seed per GPU. Usage: python -m scanet.cuhk03_queue --seeds 0 1"""
import argparse, os, subprocess, sys, time
from .cuhk03 import OUT_ROOT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    if subprocess.run(["pgrep", "-f", r"scanet\.(launch|duke|cuhk03) --seed"], capture_output=True).returncode == 0:
        sys.exit("REFUSING: a SCANet training process is already running")
    queue, active = list(dict.fromkeys(a.seeds)), {}
    while queue or active:
        for g in a.gpus:
            if g not in active and queue:
                s = queue.pop(0)
                d = os.path.join(OUT_ROOT, f"seed{s}")
                os.makedirs(d, exist_ok=True)
                log = os.path.join(d, time.strftime("launch_%Y%m%d_%H%M%S.log"))
                with open(log, "x") as fh:
                    p = subprocess.Popen([sys.executable, "-u", "-m", "scanet.cuhk03", "--seed", str(s)],
                                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)),
                                         stdout=fh, stderr=subprocess.STDOUT)
                active[g] = (s, p)
                print("START seed", s, "gpu", g, log, flush=True)
        time.sleep(30)
        for g, (s, p) in list(active.items()):
            if p.poll() is not None:
                print("END seed", s, "exit", p.returncode, flush=True)
                del active[g]

if __name__ == "__main__":
    main()
