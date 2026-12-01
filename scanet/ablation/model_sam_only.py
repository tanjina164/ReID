"""SAM Only ablation of SCANet (agreed design B1): CAM OFF, SAM ON, `sa` ON, SCHP mask supervision ON.
IAT forward: a = sa(x); z = SAM-branch(g, SAM, W2) ; out = W2(...) + x. There is NO W1 and no CAM computation.
Init: the parent SCANet builds the FULL IATs first (same RNG consumption as Full SCANet); the sa/g/SAM/W2 modules
of those IATs are then re-used as-is (same objects, no new RNG draws) and W1 is dropped. Hence, for the same seed,
all shared weights are bitwise identical to Full SCANet at initialisation (checked in tests/test_sam_only.py).
Output format is identical to scanet.model.SCANet, so losses/train/run code is unchanged.
Not verified until tests/test_sam_only.py has run."""
import torch
import torch.nn as nn

from ..model import SCANet


class IATSamOnly(nn.Module):
    def __init__(self, full_iat):
        super().__init__()
        self.in_channels = full_iat.in_channels
        self.inter_channels = full_iat.inter_channels
        self.sa = full_iat.sa
        self.g = full_iat.g
        self.SAM = full_iat.SAM
        self.W2 = full_iat.W2          # full_iat.W1 (CAM) is intentionally NOT taken

    def reduce_dimension(self, x, global_node):          # identical to scanet.model.IAT.reduce_dimension
        bs, c = global_node.size()
        x = x.transpose(1, 2).unsqueeze(3)
        x = torch.cat((x, global_node.view(bs, c, 1, 1)), 2)
        x = self.g(x).squeeze(3)
        global_node = x[:, :, -1]
        x = x[:, :, :-1].transpose(1, 2)
        return x, global_node

    def forward(self, x):
        inputs = x
        b, c, h, w = x.size()
        u = x.view(b, c, -1).mean(2)
        a = self.sa(x)
        x = torch.bmm(a.view(b, -1, h * w), x.view(b, c, -1).transpose(1, 2))
        x, u = self.reduce_dimension(x, u)
        y = self.SAM(x, u)
        y = torch.mean(y, 1)
        u = torch.cat((y, u), 1)
        y = self.W2(u.view(u.size(0), u.size(1), 1, 1))
        return y + inputs, a


class SCANetSamOnly(SCANet):
    """SCANet with IAT2/IAT3 replaced by IATSamOnly; forward is inherited unchanged."""
    def __init__(self, num_classes, pretrained=True):
        super().__init__(num_classes, pretrained=pretrained)
        self.IAT2 = IATSamOnly(self.IAT2)
        self.IAT3 = IATSamOnly(self.IAT3)
