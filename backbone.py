import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

class MobileBackbone(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        m = models.mobilenet_v3_small(weights=None)
        self.features = m.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(576, out_dim)

    def forward(self, x):
        h = self.features(x)
        g = self.pool(h).flatten(1)
        z = self.fc(g)
        return z, h
