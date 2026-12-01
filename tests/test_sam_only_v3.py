"""Tests for scanet/ablation/model_sam_only.py (SAM Only, design B1). Plain asserts; prints PASS/FAIL per check.
CPU checks + GPU forward/backward + pretrained=True (needs the resnet50-19c8e357 file / internet)."""
import copy, inspect, io, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scanet.model import SCANet, IAT, count_num_param, RESNET50_URL
from scanet.ablation.model_sam_only import SCANetSamOnly, IATSamOnly
from scanet.losses import SCANetCriterion, MaskLoss, deep_supervision

ok_all = True
def chk(c, m):
    global ok_all; ok_all &= bool(c); print("PASS" if c else "FAIL", "|", m, flush=True)
def neg(c, m):
    global ok_all; ok_all &= bool(c); print("OK  " if c else "BAD ", "| NEG-CONTROL", m, ":", "DETECTED" if c else "NOT DETECTED", flush=True)

def build(cls, pretrained=False, seed=0):
    torch.manual_seed(seed); return cls(751, pretrained=pretrained)

full = build(SCANet); sam = build(SCANetSamOnly)
fs, ss = full.state_dict(), sam.state_dict()

# ---- 1) parameters and keys
w1 = sum(p.numel() for n, p in full.named_parameters() if ".W1." in n)
nf, ns = count_num_param(full), count_num_param(sam)
print(f"params excl. classifier: full {nf:.6f} M | sam_only {ns:.6f} M | diff {nf-ns:.6f} M | W1 params {w1}")
chk(w1 == 1315328, f"W1 (CAM) parameter count = {w1} (expected 263680 + 1051648 = 1315328)")
chk(abs((nf - ns) * 1e6 - w1) < 1.0, "full - sam_only params == exactly the W1 params")
chk(abs(ns - 26.148958) < 1e-6, f"sam_only params excl. classifier = {ns:.6f} M")
w1_keys = {k for k in fs if ".W1." in k}
chk(len(w1_keys) > 0 and not any(".W1." in k for k in ss), f"no W1 key in sam_only state_dict ({len(w1_keys)} W1 keys in full)")
chk(set(ss) == set(fs) - w1_keys, "sam_only keys == full keys minus W1 keys")
iat_keys = [k for k in ss if k.startswith(("IAT2.", "IAT3."))]
chk(all(k.split(".")[1] in ("sa", "g", "SAM", "W2") for k in iat_keys), "IAT keys are only sa/g/SAM/W2")
chk(not hasattr(sam.IAT2, "W1") and not hasattr(sam.IAT3, "W1"), "no W1 attribute on IAT2/IAT3")

# ---- 2) bitwise-identical init to Full for all shared tensors (same seed)
bad = [k for k in ss if not torch.equal(ss[k], fs[k])]
chk(not bad, f"all {len(ss)} shared tensors bitwise equal to Full at init (mismatch {bad[:3]})")
alt = build(SCANetSamOnly, seed=1).state_dict()
neg(not torch.equal(alt["IAT2.g.weight"], fs["IAT2.g.weight"]), "different seed gives different IAT2.g.weight")
pt = {k: v.clone() for k, v in ss.items()}; pt["IAT3.SAM.module_l.fsm.0.weight"].view(-1)[0] += 1e-6
neg([k for k in pt if not torch.equal(pt[k], fs[k])] == ["IAT3.SAM.module_l.fsm.0.weight"], "1e-6 perturbation of one shared tensor")

# ---- 3) execution: sa, g, SAM, W2 run once per IAT; CAM code absent
sam.train(); calls = {}; hooks = []
mods = dict(sam.named_modules())
for n in ("IAT2.sa", "IAT2.g", "IAT2.SAM", "IAT2.W2", "IAT3.sa", "IAT3.g", "IAT3.SAM", "IAT3.W2"):
    hooks.append(mods[n].register_forward_hook(lambda m, i, o, n=n: calls.__setitem__(n, calls.get(n, 0) + 1)))
x = torch.randn(4, 3, 256, 128)
out = sam(x)
for h in hooks: h.remove()
chk(len(calls) == 8 and all(v == 1 for v in calls.values()), f"sa/g/SAM/W2 each executed exactly once per IAT: {calls}")
src = inspect.getsource(IATSamOnly.forward)
chk("W1" not in src and "softmax" not in src, "IATSamOnly.forward source has no W1 / CAM softmax")
chk(len(out) == 6, f"6 outputs (got {len(out)})")
y, f, ah, au, al, ash = out
chk(tuple(y.shape) == (4, 751) and tuple(f.shape) == (4, 2048), f"y {tuple(y.shape)} f {tuple(f.shape)}")
chk(tuple(ah[0].shape) == (4, 1, 32, 16) and tuple(ah[1].shape) == (4, 1, 16, 8), f"part maps IAT2 {tuple(ah[0].shape)} IAT3 {tuple(ah[1].shape)}")

# ---- 4) mask supervision is active
masks = (torch.rand(4, 4, 256, 128) > 0.5).float(); pids = torch.tensor([0, 0, 1, 1])
t5, p5 = SCANetCriterion(751, 0.3, 0.5)(out, pids, masks)
t0, p0 = SCANetCriterion(751, 0.3, 0.0)(out, pids, masks)
chk(p5["mask"].item() > 0, f"mask loss > 0 ({p5['mask'].item():.4f})")
chk(abs((t5 - t0).item() - 0.5 * p5["mask"].item()) < 1e-5, "total(alpha .5) - total(alpha 0) == 0.5 * mask loss")
chk(abs(t0.item() - (p0["xent"] + p0["tri"]).item()) < 1e-5, "alpha 0 -> total == xent + tri")
sam.zero_grad()
ml = sum(deep_supervision(MaskLoss(), a, masks[:, i:i + 1]) for i, a in enumerate((ah, au, al, ash))) / 4.0
ml.backward()
g2, g3 = sam.IAT2.sa.conv.conv.weight.grad, sam.IAT3.sa.conv.conv.weight.grad
chk(g2 is not None and g3 is not None and float(g2.abs().sum()) > 0 and float(g3.abs().sum()) > 0, "mask loss alone gives non-zero gradient to IAT2.sa and IAT3.sa")

# ---- 5) CPU forward/backward: all params get grad
sam.zero_grad(); out = sam(x); y = out[0]
(y.sum() + sum(a.sum() for g in out[2:] for a in g)).backward()
nog = [n for n, p in sam.named_parameters() if p.grad is None]
chk(not nog, f"CPU backward: all params get grad (None: {nog[:3]})")

# ---- 6) exact equivalence with the full IAT when CAM contributes nothing (W1 BN zero-init)
for c in (512, 1024):
    torch.manual_seed(1); fi = IAT(c); so = IATSamOnly(copy.deepcopy(fi)); fi.train(); so.train()
    xi = torch.randn(2, c, 8, 4)
    with torch.no_grad():
        of, af = fi(xi); o2, a2 = so(xi)
    chk(torch.equal(of, o2) and torch.equal(af, a2), f"c={c}: sam_only IAT == full IAT at init (max diff out {(of-o2).abs().max():.2e}, a {(af-a2).abs().max():.2e})")
    fi2 = copy.deepcopy(fi); fi2.W1[1].weight.data.fill_(1.0); fi2.train()
    with torch.no_grad(): of2, _ = fi2(xi)
    neg(not torch.allclose(of2, o2, atol=1e-4), f"c={c}: full IAT with active CAM differs from sam_only")
    so_ref = copy.deepcopy(so); so_ref.W2[1].weight.data.fill_(1.0)
    with torch.no_grad(): o2n, _ = so_ref(xi)
    chk(float((o2n - o2).abs().max()) > 1e-6, f"c={c}: W2 branch is active once BN weight is non-zero (max diff {(o2n-o2).abs().max():.2e})")
    so3 = copy.deepcopy(so_ref); so3.W2[0].weight.data.add_(0.5)
    with torch.no_grad(): o3, _ = so3(xi)
    neg(float((o3 - o2n).abs().max()) > 1e-6, f"c={c}: perturbing W2 conv changes output (max diff {(o3-o2n).abs().max():.2e})")

# ---- 7) strict checkpoint round-trip and no silent cross-loading with Full
buf = io.BytesIO(); torch.save({k: v.clone() for k, v in sam.state_dict().items()}, buf); buf.seek(0)
sd2 = torch.load(buf, map_location="cpu", weights_only=False)
m2 = SCANetSamOnly(751, pretrained=False); m2.load_state_dict(sd2, strict=True)
chk(all(torch.equal(m2.state_dict()[k], sd2[k]) for k in sd2), "strict save/load round-trip, all tensors equal")
try: SCANet(751, pretrained=False).load_state_dict(sd2, strict=True); r = False
except RuntimeError: r = True
neg(r, "strict load of a sam_only state_dict into Full SCANet is refused")
try: SCANetSamOnly(751, pretrained=False).load_state_dict(fs, strict=True); r = False
except RuntimeError: r = True
neg(r, "strict load of a Full state_dict into SCANetSamOnly is refused")

# ---- 8) GPU forward/backward
if torch.cuda.is_available():
    g = build(SCANetSamOnly).cuda().train(); xg = x.cuda()
    og = g(xg); (og[0].sum() + sum(a.sum() for t in og[2:] for a in t)).backward()
    chk(all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters()), "GPU forward/backward: all grads present and finite")
    chk(all(torch.isfinite(t).all() for t in (og[0], og[1])), "GPU outputs finite")
    del g, og
else:
    chk(False, "CUDA not available")

# ---- 9) pretrained=True against the real resnet50-19c8e357 file
try:
    sdf = torch.hub.load_state_dict_from_url(RESNET50_URL, progress=False, check_hash=True, weights_only=False)
    fp = build(SCANet, True).state_dict(); sp = build(SCANetSamOnly, True).state_dict()
    bb = [k for k in sdf if not k.startswith("fc.")]
    bad = [k for k in bb if k not in sp or not torch.equal(sp[k], sdf[k])]
    import torchvision
    with torch.random.fork_rng(devices=[]):
        tvk = {k for k in torchvision.models.resnet50().state_dict() if not k.startswith("fc.") and not k.endswith("num_batches_tracked")}
    chk(set(bb) == tvk and not bad, f"pretrained=True: {len(bb)} backbone tensors == torchvision key-set ({len(tvk)}) and equal the file (only-in-file {sorted(set(bb)-tvk)[:3]}, only-in-tv {sorted(tvk-set(bb))[:3]}, mismatch {bad[:3]})")
    bad = [k for k in sp if not torch.equal(sp[k], fp[k])]
    chk(not bad, f"pretrained=True: all {len(sp)} shared tensors bitwise equal to Full (mismatch {bad[:3]})")
    chk(not any(k in sdf for k in sp if k.startswith(("IAT2.", "IAT3.", "bn.", "classifier."))), "no new-layer key overwritten by the file")
except Exception as e:
    chk(False, f"pretrained=True check failed: {repr(e)[:200]}")

print("TEST:", "ALL PASS" if ok_all else "FAILED")
sys.exit(0 if ok_all else 1)
