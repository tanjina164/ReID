import sys, json, time, types, importlib, statistics, torch, torch.nn as nn
from fvcore.nn import FlopCountAnalysis
sys.path.insert(0, "/kaggle/working/ReID")
import scanet
from scanet.model import SCANet
pkg = types.ModuleType("scanet.ablation")
pkg.__path__ = ["/kaggle/working/analysis/variants"]
sys.modules["scanet.ablation"] = pkg
load = lambda m, c: getattr(importlib.import_module("scanet.ablation." + m), c)
V = {"plain_r50": load("model_plain", "PlainR50"),
     "cam_only": load("model_cam_only", "SCANetCamOnly"),
     "sam_only": load("model_sam_only", "SCANetSamOnly"),
     "full_scanet": SCANet}

class Feat(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(x)[1]

models, out = {}, {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "input": "256x128", "rounds": 3}
for n, C in V.items():
    m = C(751, pretrained=False); m.classifier = nn.Identity()
    models[n] = Feat(m).eval()
    fc = FlopCountAnalysis(models[n], torch.randn(1, 3, 256, 128)); fc.unsupported_ops_warnings(False)
    out[n] = {"params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 3),
              "GMACs": round(fc.total() / 1e9, 3), "bs1": [], "bs64": []}

for rnd in range(3):
    for n, m in models.items():
        m.cuda()
        for bs in (1, 64):
            x = torch.randn(bs, 3, 256, 128).cuda()
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            t = []
            with torch.inference_mode():
                for i in range(220):
                    torch.cuda.synchronize(); s = time.perf_counter()
                    m(x); torch.cuda.synchronize()
                    if i >= 20: t.append((time.perf_counter() - s) * 1000)
            out[n][f"bs{bs}"].append(round(statistics.median(t), 2))
            out[n][f"bs{bs}_peak_MB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        m.cpu()
json.dump(out, open("/kaggle/working/analysis/complexity_variants.json", "w"), indent=1)
print(json.dumps(out, indent=1))
