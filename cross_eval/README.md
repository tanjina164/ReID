# Zero-shot cross-dataset evaluation (Market-1501 -> DukeMTMC-reID, CUHK03)

- No training or fine-tuning on target datasets.
- Checkpoint: Full SCANet, seed 1, final epoch (60), train git 86fcf37.
- Checkpoint sha256 and eval git commit are recorded in each JSON.
- cross_eval.py sha256: 7343a275b6ff1cb47d75d2f322903483aa980117e56d3d815fd2c54106cb336f
- The script was run from /kaggle/working/cross_eval (outside the repo), with PYTHONPATH set to the repo root.
- Preprocessing and re-ranking settings: scanet/data.py and scanet/evaluation.py.
- CUHK03: new protocol, detected and labeled reported separately.
- seed1_market.json is the source-domain sanity check.
- Limitation: single seed, preliminary. DukeMTMC-reID was taken down in 2019 and is not a headline benchmark.
