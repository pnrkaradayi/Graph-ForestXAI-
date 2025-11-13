import torch, torch.nn.functional as F
from .slic_rag import slic_superpixels, rag_from_labels
from .models.gfxai import gradcam, leaf_entropy

def train_epoch(model, loader, device, opt, lambda_leaf=0.05, lambda_cons=0.1):
    model.train()
    ce_sum=0; n=0
    for x,y,_ in loader:
        x=x.to(device); y=y.to(device)
        gvec_batch=[]
        for i in range(x.size(0)):
            lbl = slic_superpixels(x[i,0].detach().cpu(), n_segments=600, compactness=12.0)
            gvec = rag_from_labels(lbl, x[i,0])
            gvec_batch.append(gvec)
        gvec_batch = torch.stack(gvec_batch,0).to(device)
        yhat, feat, f, aux = model(x, gvec_batch)
        ce = F.cross_entropy(yhat, y)
        ent = leaf_entropy(aux[2])
        grads = torch.autograd.grad(F.cross_entropy(yhat, y, reduction='sum'), feat, retain_graph=True, create_graph=True)[0]
        cam = gradcam(feat, grads).detach()
        cons = 0.0*ce
        loss = ce + lambda_leaf*ent + lambda_cons*cons
        opt.zero_grad(); loss.backward(); opt.step()
        ce_sum += ce.item()*x.size(0); n+=x.size(0)
    return ce_sum/n
