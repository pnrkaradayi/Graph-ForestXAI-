import torch, torch.nn as nn, torch.nn.functional as F

class NDF(nn.Module):
    def __init__(self, in_dim, n_classes=2, n_trees=10, depth=8):
        super().__init__()
        self.n_trees=n_trees; self.depth=depth; self.n_internal=2**depth-1; self.n_leaf=2**depth
        self.W = nn.Parameter(torch.zeros(n_trees, self.n_internal, in_dim))
        self.b = nn.Parameter(torch.zeros(n_trees, self.n_internal))
        self.leaf = nn.Parameter(torch.full((n_trees, self.n_leaf, n_classes), 1.0/n_classes))
        nn.init.normal_(self.W, std=0.05); nn.init.normal_(self.b, std=0.01)

    def forward(self, f):
        B = f.size(0)
        W = self.W.unsqueeze(0).expand(B,-1,-1,-1)
        b = self.b.unsqueeze(0).expand(B,-1,-1)
        g = torch.sigmoid((W@f.unsqueeze(-1)).squeeze(-1)+b)
        idxs = torch.arange(self.n_leaf, device=f.device).unsqueeze(0).unsqueeze(0).expand(B,self.n_trees,-1)
        bits = ((idxs.unsqueeze(-1) >> torch.arange(self.depth-1,-1,-1, device=f.device)) & 1).float()
        prob = torch.ones(B, self.n_trees, self.n_leaf, device=f.device)
        for d in range(self.depth):
            start = 2**d -1
            idx = start + torch.sum(bits[...,:d], dim=-1).long() if d>0 else torch.zeros_like(idxs)
            take_left = 1.0-bits[...,d]
            take_right= bits[...,d]
            sel = torch.gather(g, 2, idx)
            prob = prob * (sel*take_left + (1-sel)*take_right)
        leaf = torch.softmax(self.leaf, dim=-1)
        out = torch.einsum('btl,tlc->btc', prob, leaf).mean(1)
        return out, (g, prob, leaf)
