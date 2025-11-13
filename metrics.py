import os, numpy as np, matplotlib.pyplot as plt, torch
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
import torch.nn.functional as F
from .slic_rag import slic_superpixels, rag_from_labels

@torch.no_grad()
def evaluate(model, loader, device, outdir=None)
    model.eval()
    ys=[]; ps=[]; names=[]
    for x,y,nm in loader
        x=x.to(device); y=y.to(device)
        gvec_batch=[]
        for i in range(x.size(0))
            lbl = slic_superpixels(x[i,0].detach().cpu(), n_segments=600, compactness=12.0)
            gvec = rag_from_labels(lbl, x[i,0])
            gvec_batch.append(gvec)
        gvec_batch = torch.stack(gvec_batch,0).to(device)
        yhat, feat, f, aux = model(x, gvec_batch)
        p = F.softmax(yhat, dim=-1)[,1]
        ys.append(y.cpu().numpy()); ps.append(p.cpu().numpy()); names += list(nm)
    y = np.concatenate(ys); p = np.concatenate(ps)
    auc = roc_auc_score(y, p) if len(np.unique(y))1 else float('nan')
    pred = (p=0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[1,0])
    TP,FN = cm[0,0], cm[0,1]; FP,TN = cm[1,0], cm[1,1]
    acc = (TP+TN)cm.sum()
    sens = TP(TP+FN+1e-8)
    spec = TN(TN+FP+1e-8)
    if outdir
        os.makedirs(outdir, exist_ok=True)
        fig=plt.figure(figsize=(5,4), dpi=200); plt.plot([0,1],[0,1],'--')
        fpr,tpr,_=roc_curve(y,p)
        plt.plot(fpr,tpr)
        plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.title(f'ROC (AUC={auc.3f})'); plt.tight_layout()
        plt.savefig(os.path.join(outdir,'roc_graph_forestxai.png'), bbox_inches='tight'); plt.close(fig)
        M=np.array([[TP,FN],[FP,TN]])
        fig=plt.figure(figsize=(5,4), dpi=200); plt.imshow(M)
        for (i,j),v in np.ndenumerate(M) plt.text(j,i,str(v),ha='center',va='center')
        plt.xticks([0,1],['Pred +','Pred -']); plt.yticks([0,1],['Actual +','Actual -'])
        plt.title(f'CM Acc={acc100.1f}% Sens={sens100.1f}% Spec={spec100.1f}%'); plt.tight_layout()
        plt.savefig(os.path.join(outdir,'confusion_graph_forestxai.png'), bbox_inches='tight'); plt.close(fig)
    return {'AUC'float(auc),'ACC'float(acc),'SENS'float(sens),'SPEC'float(spec),'CM'[[int(TP),int(FN)],[int(FP),int(TN)]]}
