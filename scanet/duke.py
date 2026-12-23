"""DukeMTMC-reID launcher: same recipe and launch.py as Market-1501; only dataset, masks and filename asserts differ."""
import functools, glob, os.path as osp, sys
from . import data as D, run as R, launch as L

DUKE = "/kaggle/input/datasets/whurobin/dukemtmcreid"
DUKE_MASKS = "/kaggle/input/datasets/jiniyatanjina/mask-file-duke/duke_masks"
OUT_ROOT = "/kaggle/working/runs_duke"

def process_dir_duke(dir_path, mask_root=None, relabel=False):
    paths = sorted(glob.glob(osp.join(dir_path, "*.jpg")))
    parsed = [tuple(map(int, D._PATTERN.search(osp.basename(p)).groups())) for p in paths]
    pids = sorted({pid for pid, _ in parsed if pid != -1})
    pid2label = {pid: i for i, pid in enumerate(pids)}
    items = []
    for p, (pid, camid) in zip(paths, parsed):
        if pid == -1:
            continue
        assert pid >= 0 and 1 <= camid <= 8, p
        if mask_root is not None:
            stem = osp.splitext(osp.basename(p))[0]
            mp = tuple(osp.join(mask_root, stem, n + ".png") for n in D.MASK_NAMES)
            for q in mp:
                assert osp.exists(q), q
            path = (p,) + mp
        else:
            path = p
        items.append((path, pid2label[pid] if relabel else pid, camid - 1))
    return items, len(pids), len(items)

def patch():
    D.process_dir = process_dir_duke
    R.fit = functools.partial(R.fit, market=DUKE, masks=DUKE_MASKS)

if __name__ == "__main__":
    if not any(a.startswith("--out_root") for a in sys.argv):
        sys.argv += ["--out_root", OUT_ROOT]
    patch()
    L.main()
