import os, random, numpy as np, torch

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def device_auto():
    return 'cuda' if torch.cuda.is_available() else 'cpu'
