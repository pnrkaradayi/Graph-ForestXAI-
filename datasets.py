import os
from glob import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class CTDataset(Dataset):
    def __init__(self, root, split, img_size=256):
        self.paths = []
        for cls in ["healthy","tumor"]:
            cls_dir = os.path.join(root, split, cls)
            imgs = sorted(glob(os.path.join(cls_dir, "*.png")) + glob(os.path.join(cls_dir, "*.jpg")) + glob(os.path.join(cls_dir, "*.jpeg")))
            label = 0 if cls=="healthy" else 1
            self.paths += [(p, label) for p in imgs]
        self.tf = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5],[0.5]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p, y = self.paths[i]
        x = Image.open(p).convert("L")
        x = self.tf(x).repeat(3,1,1)
        return x, torch.tensor(y, dtype=torch.long), os.path.basename(p)
