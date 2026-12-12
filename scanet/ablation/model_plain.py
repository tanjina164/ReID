"""Plain ResNet50 ablation baseline: NO CAM, NO SAM (IAT2/IAT3 removed), NO mask loss.
Same backbone (last stride 1), avgpool -> BN1d(2048) -> Linear, same data pipeline and augmentation as Full SCANet.
Init: the parent SCANet builds everything first (same RNG consumption as Full SCANet), then IAT2/IAT3 are deleted.
Output: (y, f) only; f = post-BN feature (= test feature, as in scanet.evaluation).
Not verified until tests have run."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import SCANet
from ..losses import SCANetCriterion


class PlainR50(SCANet):
    def __init__(self, num_classes, pretrained=True):
        super().__init__(num_classes, pretrained=pretrained)
        del self.IAT2
        del self.IAT3

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.maxpool(self.relu(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        f = F.avg_pool2d(x, x.size()[2:])
        f = f.view(f.size(0), -1)
        f = self.bn(f)
        y = self.classifier(f)
        return y, f


class PlainCriterion(SCANetCriterion):
    """total = CE_smooth + cosine triplet. Mask term removed (alpha argument accepted but unused)."""
    def forward(self, model_out, pids, masks):
        y, f = model_out
        xent = self.xent(y, pids)
        tri = self.tri(f, pids)
        total = xent + tri
        return total, {"xent": xent.detach(), "tri": tri.detach(),
                       "mask": torch.zeros((), device=total.device)}
