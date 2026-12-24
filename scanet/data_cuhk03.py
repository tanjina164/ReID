"""CUHK03 (767/700 new split) item lists, same format as scanet.data.process_dir."""
import json
import os.path as osp
import re

from .data import MASK_NAMES


def load_split(root, split, variant="detected", mask_root=None):
    """Returns (items, num_pids, num_imgs); item = (path, pid, camid), camid 0-based.
    With mask_root (train): path = (img, head, upper, lower, shoes)."""
    assert split in ("train", "query", "gallery")
    assert variant in ("detected", "labeled")
    with open(osp.join(root, f"splits_new_{variant}.json")) as f:
        data = json.load(f)
    assert len(data) == 1
    entries = [(re.split(r"[\\\\/]", p)[-1], pid, camid) for p, pid, camid in data[0][split]]
    items = []
    for name, pid, camid in sorted(entries):
        path = osp.join(root, f"images_{variant}", name)
        assert osp.exists(path), path
        assert camid in (1, 2), camid
        if mask_root is not None:
            stem = osp.splitext(name)[0]
            masks = tuple(osp.join(mask_root, stem, n + ".png") for n in MASK_NAMES)
            for q in masks:
                assert osp.exists(q), q
            path = (path,) + masks
        items.append((path, pid, camid - 1))
    return items, len({pid for _, pid, _ in items}), len(items)
