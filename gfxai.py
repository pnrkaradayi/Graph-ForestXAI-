import torch, torch.nn as nn, torch.nn.functional as F
from .backbone import MobileBackbone
from .ndf import NDF

class GraphForestXAI(nn.Module):
    def __init__(self, gdim=1+1+1+16, enc_dim=256, n_classes=2, n_trees=10, depth=8):
        super().__init__()
        self.backbone = MobileBackbone(out_dim=enc_dim)
        self.gproj = nn.Sequential(nn.LayerNorm(2*(gdim)+4), nn.Linear(2*(gdim)+4, enc_dim))
        self.head = NDF(in_dim=enc_dim*2, n_classes=n_classes, n_trees=n_trees, depth=depth)

    def forward(self, x, gvec):
        c, feat = self.backbone(x)
        gv = self.gproj(gvec)
        f = torch.cat([c, gv], dim=1)
        y, aux = self.head(f)
        return y, feat, f, aux

def gradcam(feat, grad):
    w = grad.mean(dim=(2,3), keepdim=True)
    cam = (w*feat).sum(1, keepdim=True)
    cam = torch.relu(cam)
    cam = (cam - cam.min())/(cam.max()-cam.min()+1e-8)
    return cam

def leaf_entropy(leaf):
    p = torch.softmax(leaf, dim=-1)
    ent = (p*torch.log(p+1e-12)).sum(-1).mean()
    return ent
