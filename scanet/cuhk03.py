"""CUHK03 detected (767/700) launcher: same recipe and launch.py as Market-1501; only dataset and masks differ."""
import functools, os.path as osp, sys
from . import data as D, run as R, launch as L
from .data_cuhk03 import load_split

CUHK03 = "/kaggle/input/datasets/priyanagda/cuhk03/archive"
CUHK03_MASKS = "/kaggle/input/datasets/jiniyatanjina/chuk-masks"
OUT_ROOT = "/kaggle/working/runs_cuhk03"
SPLITS = {"bounding_box_train": "train", "query": "query", "bounding_box_test": "gallery"}
EXPECTED = {"train": (7365, 767), "query": (1400, 700), "gallery": (5332, 700)}

def process_dir_cuhk03(dir_path, mask_root=None, relabel=False):
    root, name = osp.split(dir_path)
    split = SPLITS[name]
    items, n_ids, n = load_split(root, split, "detected", mask_root)
    assert (n, n_ids) == EXPECTED[split], (split, n, n_ids)
    if relabel:
        pid2label = {pid: i for i, pid in enumerate(sorted({pid for _, pid, _ in items}))}
        items = [(path, pid2label[pid], camid) for path, pid, camid in items]
    return items, n_ids, n

def patch():
    D.process_dir = process_dir_cuhk03
    R.fit = functools.partial(R.fit, market=CUHK03, masks=CUHK03_MASKS)

if __name__ == "__main__":
    if not any(a.startswith("--out_root") for a in sys.argv):
        sys.argv += ["--out_root", OUT_ROOT]
    patch()
    L.main()
