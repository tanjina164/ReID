import sys, json, time, hashlib, statistics, torch, torch.nn as nn, torchvision
from fvcore.nn import FlopCountAnalysis
sys.path.insert(0, "/kaggle/working/ReID")
from scanet.model import SCANet

W = "/kaggle/input/datasets/jiniyatanjina/full-scanet-training-weights/model_ep60.pt"
sha = hashlib.sha256(open(W, "rb").read()).hexdigest()
assert sha == "c08b15111003c5029071a3bf0d525c769249efc7027d029613cd285ea5355fe3", sha

full = SCANet(751, pretrained=False)
full.load_state_dict(torch.load(W, map_location="cpu", weights_only=False)["model"], strict=True)
full.classifier = nn.Identity()
class Feat(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(x)[1]

base = torchvision.models.resnet50(weights=None)
base.layer4[0].conv2.stride = (1, 1); base.layer4[0].downsample[0].stride = (1, 1)
base.fc = nn.BatchNorm1d(2048)

out = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "precision": "FP32"}
for name, m in [("resnet50_ls1_bnneck", base), ("full_scanet", Feat(full))]:
    m = m.eval().cuda()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    for h, w in [(256, 128), (128, 64)]:
        x = torch.randn(1, 3, h, w).cuda()
        fc = FlopCountAnalysis(m, x)
        r = {"params_M": round(params, 3), "GMACs": round(fc.total() / 1e9, 3),
             "uncounted_ops": dict(fc.unsupported_ops())}
        for bs in (1, 64):
            x = torch.randn(bs, 3, h, w).cuda()
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            t = []
            with torch.inference_mode():
                for i in range(220):
                    torch.cuda.synchronize(); s = time.perf_counter()
                    m(x); torch.cuda.synchronize()
                    if i >= 20: t.append((time.perf_counter() - s) * 1000)
            r[f"bs{bs}_ms_median"] = round(statistics.median(t), 2)
            r[f"bs{bs}_peak_MB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        out[f"{name}@{h}x{w}"] = r
    m.cpu()
json.dump(out, open("/kaggle/working/analysis/complexity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
