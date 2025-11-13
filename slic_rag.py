import math, numpy as np, torch
from collections import defaultdict

def slic_superpixels(x, n_segments=600, compactness=12.0):
    try:
        from skimage.segmentation import slic
        img = x.detach().cpu().numpy()
        if img.ndim==3:
            img = np.transpose(img,(1,2,0))
        img = (img - img.min())/(img.max()-img.min()+1e-8)
        lbl = slic(img, n_segments=n_segments, compactness=compactness, start_label=0)
        return lbl.astype(np.int32)
    except Exception:
        H, W = x.shape[-2], x.shape[-1]
        gh = int(math.sqrt(n_segments)); gw = max(1, n_segments//max(1,gh))
        ys = np.linspace(0,H,gh+1).astype(int); xs = np.linspace(0,W,gw+1).astype(int)
        lbl = np.zeros((H,W), np.int32); idx=0
        for i in range(gh):
            for j in range(gw):
                lbl[ys[i]:ys[i+1], xs[j]:xs[j+1]] = idx; idx+=1
        return lbl

def rag_from_labels(lbl, img):
    H,W = lbl.shape
    n = int(lbl.max()+1)
    feats = np.zeros((n, 1+1+1+16), dtype=np.float32)
    flat = img.view(1,H,W).detach().cpu().numpy().reshape(H,W)
    vals = defaultdict(list)
    for i in range(H):
        for j in range(W):
            vals[lbl[i,j]].append(flat[i,j])
    for k in range(n):
        v = np.array(vals[k]) if k in vals else np.zeros((1,))
        mu = v.mean() if v.size>0 else 0.0
        var = v.var() if v.size>0 else 0.0
        hist,_ = np.histogram(v, bins=16, range=(-1,1), density=True)
        ent = -(hist*(np.log(hist+1e-12))).sum()
        feats[k,0]=mu; feats[k,1]=var; feats[k,2]=ent; feats[k,3:]=hist
    edges = set()
    for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
        ii = np.clip(np.arange(H)[:,None]+di,0,H-1)
        jj = np.clip(np.arange(W)[None,:]+dj,0,W-1)
        a = lbl; b = lbl[ii, jj]
        mask = a!=b
        es = np.stack([a[mask], b[mask]],1)
        for u,v in es:
            if u!=v:
                e=(int(min(u,v)),int(max(u,v))); edges.add(e)
    edges = list(edges)
    w = np.zeros((len(edges),), dtype=np.float32)
    for idx,(u,v) in enumerate(edges):
        w[idx] = abs(feats[u,0]-feats[v,0]) + 0.4*np.linalg.norm(feats[u,3:]-feats[v,3:])
    deg = np.zeros((n,), np.float32)
    for (u,v) in edges:
        deg[u]+=1; deg[v]+=1
    if len(w)>0:
        gvec = np.concatenate([
            feats.mean(0),
            feats.std(0),
            np.array([deg.mean(), deg.std(), w.mean(), w.std()]).astype(np.float32)
        ],0)
    else:
        gvec = np.concatenate([feats.mean(0), feats.std(0), np.zeros((4,),np.float32)],0)
    return torch.tensor(gvec, dtype=torch.float32)
