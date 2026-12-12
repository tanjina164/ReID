"""Plain ResNet50 ablation checks: no attention module, no mask loss/supervision, same init as Full SCANet."""
import os, sys, inspect
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn
from scanet.model import SCANet, count_num_param
from scanet import run as R
from scanet.ablation.model_plain import PlainR50, PlainCriterion
from scanet.losses import SCANetCriterion

n = 0
def ok(name, cond, extra=""):
    global n
    assert cond, "FAIL: " + name + " " + str(extra)
    n += 1; print("PASS", n, name, extra)

def build(cls, seed=0):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    return cls(751, pretrained=False)

full, plain = build(SCANet), build(PlainR50)

# 1. no attention modules / keys
bad = ("IAT", "SAM", "sa", "W1", "W2", "Wcompute", "Gconv", "SpatialAttn", "attn", "attention")
names = [k for k, _ in plain.named_modules()]
ok("no IAT/SAM/CAM attribute", not hasattr(plain, "IAT2") and not hasattr(plain, "IAT3"))
ok("no attention class in module tree",
   not any(t in type(m).__name__ for m in plain.modules() for t in ("IAT", "SAM", "Wcompute", "Gconv", "SpatialAttn")))
ok("no attention key in state_dict", not any(any(p in ("IAT2","IAT3","SAM","sa","W1","W2","g") for p in k.split(".")) for k in plain.state_dict()))
ok("top-level modules", sorted(dict(plain.named_children())) ==
   sorted(["conv1","bn1","relu","maxpool","layer1","layer2","layer3","layer4","bn","classifier"]),
   sorted(dict(plain.named_children())))

# 2. same init as Full SCANet for all shared weights (bitwise)
fs, ps = full.state_dict(), plain.state_dict()
ok("plain keys subset of full keys", set(ps) <= set(fs))
ok("shared weights bitwise equal", all(torch.equal(fs[k], ps[k]) for k in ps), f"{len(ps)} tensors")
ok("only IAT keys dropped", all(k.split(".")[0] in ("IAT2", "IAT3") for k in set(fs) - set(ps)))

# 3. params
p = count_num_param(plain)
print("params excl. classifier (M):", p)
ok("param count in expected range 23.4-23.6 M", 23.4 < p < 23.6, p)

# 4. forward / backward, mask independence, mask term never called
dev = "cuda"
plain, full = plain.to(dev).train(), full.to(dev).train()
crit = PlainCriterion(751, 0.3, 0.5).to(dev)
torch.manual_seed(1)
x = torch.randn(16, 3, 256, 128, device=dev)
pids = torch.arange(4, device=dev).repeat_interleave(4)
out = plain(x)
ok("output is (y, f) 2-tuple", isinstance(out, tuple) and len(out) == 2 and out[0].shape == (16, 751) and out[1].shape == (16, 2048))
crit.mask.forward = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mask loss called"))
m0, m1 = torch.zeros(16, 4, 256, 128, device=dev), torch.ones(16, 4, 256, 128, device=dev)
t0, parts0 = crit(out, pids, m0)
t1, parts1 = crit(out, pids, m1)
ok("loss independent of masks, mask loss never called", torch.equal(t0, t1) and float(parts0["mask"]) == 0.0)
ok("total == xent + tri", torch.allclose(t0, parts0["xent"] + parts0["tri"]))
t0.backward()
ok("all params get grad", all(q.grad is not None for q in plain.parameters()))
ok("no NaN grad", all(torch.isfinite(q.grad).all() for q in plain.parameters()))

# 5. R.fit swap would use these classes (names resolved from run.py globals)
src = inspect.getsource(R.fit)
ok("fit builds model/criterion from run.py globals", "SCANet(ncls" in src and "SCANetCriterion(ncls" in src)
R.SCANet, R.SCANetCriterion = PlainR50, PlainCriterion
ok("swap assignable", R.SCANet is PlainR50 and R.SCANetCriterion is PlainCriterion)
print("ALL", n, "CHECKS PASSED")
