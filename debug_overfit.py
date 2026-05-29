import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
import json
import pandas as pd
import numpy as np

# Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))
import data_utils
from RL_GAT2T.model import HybridTransformer
# Import the Dataset class from your training script
from train_i0_fixed import CompilerDataset

# Config
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = os.path.join(current_dir, "data")
FEATURES_FILE = os.path.join(DATA_DIR, "features.csv")
LABELS_FILE = os.path.join(DATA_DIR, "best_labels.csv")
VOCAB_FILE = os.path.join(DATA_DIR, "vocab.json")

def main():
    print("🧪 STARTING OVERFIT TEST")
    
    # 1. Load Data
    full_df = data_utils.load_fused_dataset(FEATURES_FILE, LABELS_FILE)
    with open(VOCAB_FILE, 'r') as f: vocab = json.load(f)
    
    # Take ONLY 16 examples
    tiny_df = full_df.iloc[:16]
    ds = CompilerDataset(tiny_df, vocab)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    
    print(f"Overfitting on {len(ds)} examples...")

    # 2. Model (Tiny)
    model = HybridTransformer(
        input_dim=ds.feature_dim, vocab_size=len(vocab),
        hidden_dim=128, dec_layers=2, heads=4, dropout=0.0, max_len=25
    ).to(DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab["<PAD>"])
    
    # 3. Loop
    model.train()
    for epoch in range(500):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x, y[:, :-1])
            loss = criterion(out.reshape(-1, len(vocab)), y[:, 1:].reshape(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1} Loss: {loss.item():.6f}")
            if loss.item() < 0.1:
                print("✅ SANITY CHECK PASSED: Model can memorize.")
                return

    print("❌ SANITY CHECK FAILED: Model cannot learn even 16 items.")

if __name__ == "__main__":
    main()