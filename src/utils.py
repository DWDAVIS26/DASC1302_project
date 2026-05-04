import os
import numpy as np
import random

def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def load_tickers(path="configs/dow30.txt"):
    with open(path) as f:
        return [line.strip() for line in f]