import os, json, argparse, torch
from torch.utils.data import DataLoader
from gf.utils import set_seed, device_auto
from gf.datasets import CTDataset
from gf.models.gfxai import GraphForestXAI
from gf.train import train_epoch
from gf.metrics import evaluate

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', type=str, required=True)
    ap.add_argument('--img_size', type=int, default=256)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=str, default='outputs')
    ap.add_argument('--trees', type=int, default=10)
    ap.add_argument('--depth', type=int, default=8)
    args=ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = device_auto()

    train_set = CTDataset(args.data, 'train', img_size=args.img_size)
    test_set  = CTDataset(args.data, 'test',  img_size=args.img_size)
    train_loader = DataLoader(train_set, batch_size=args.bs, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=args.bs, shuffle=False, num_workers=2, pin_memory=True)

    gdim = 1+1+1+16
    model = GraphForestXAI(gdim=gdim, enc_dim=256, n_classes=2, n_trees=args.trees, depth=args.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)

    best = -1
    for ep in range(1, args.epochs+1):
        tr = train_epoch(model, train_loader, device, opt, lambda_leaf=0.05, lambda_cons=0.1)
        met = evaluate(model, test_loader, device, outdir=args.out if ep==args.epochs else None)
        score = met['AUC']
        if score>best:
            best=score
            torch.save(model.state_dict(), os.path.join(args.out,'best.pt'))
        print(json.dumps({'epoch':ep,'train_ce':tr,'AUC':met['AUC'],'ACC':met['ACC'],'SENS':met['SENS'],'SPEC':met['SPEC']}))

    met = evaluate(model, test_loader, device, outdir=args.out)
    with open(os.path.join(args.out,'metrics.json'),'w') as f: json.dump(met,f, indent=2)

if __name__=='__main__':
    main()
