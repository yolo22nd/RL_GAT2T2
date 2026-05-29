import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import json
import os
import sys
import pickle

# Setup Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
rl_dir = os.path.dirname(current_dir)
sys.path.append(rl_dir)

import data_utils
from RL_GAT2T.experimental_model import ConditionalCompilerPolicy # <--- THE NEW MODEL

# Config
DATA_DIR = os.path.join(current_dir, "data")
SPLIT_DIR = os.path.join(DATA_DIR, "splits")
FEATURES_FILE = os.path.join(DATA_DIR, "features_clean.csv")
LABELS_FILE = os.path.join(DATA_DIR, "i0_labels_complete.csv")
VOCAB_FILE = os.path.join(DATA_DIR, "vocab.json")
SAVE_DIR = os.path.join(current_dir, "saved_models")
MODEL_SAVE_PATH = os.path.join(SAVE_DIR, "Experimental_i0.pth")
ARTIFACTS_PATH = os.path.join(SAVE_DIR, "experimental_artifacts.pkl")

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0005
HIDDEN_DIM = 256
HEADS = 8
LAYERS = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ConditionalDataset(Dataset):
    def __init__(self, dataframe, vocab, scaler=None):
        self.vocab = vocab
        
        # Meta cols to drop
        meta_cols = ['benchmark_name', 'opt_sequence', 'speedup', 'runtime', 'generations', 'source_path', 'merge_key', 'key', 'local_path', 'original_path']
        feat_cols = [c for c in dataframe.columns if c not in meta_cols]
        
        # Features
        raw_features = dataframe[feat_cols].values
        raw_features = pd.to_numeric(raw_features.flatten(), errors='coerce').reshape(raw_features.shape)
        raw_features = np.nan_to_num(raw_features).astype(np.float32)
        self.feature_dim = raw_features.shape[1]

        if scaler is None:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(raw_features)
        else:
            self.scaler = scaler
            self.features = self.scaler.transform(raw_features)
        self.features = self.features.astype(np.float32)
        
        # Targets
        self.sequences = dataframe['opt_sequence'].values
        
        # CONDITIONING: Load Speedup as the Target
        self.targets = dataframe['speedup'].values.astype(np.float32)

    def tokenize(self, seq):
        toks = [self.vocab["<SOS>"]]
        if pd.notna(seq):
            for op in str(seq).split(','):
                raw_op = op.strip()
                if raw_op in self.vocab: toks.append(self.vocab[raw_op])
                elif f"-{raw_op}" in self.vocab: toks.append(self.vocab[f"-{raw_op}"])
                elif raw_op.lstrip('-') in self.vocab: toks.append(self.vocab[raw_op.lstrip('-')])
        toks.append(self.vocab["<EOS>"])
        if len(toks) < 25: toks += [self.vocab["<PAD>"]] * (25 - len(toks))
        return torch.tensor(toks[:25], dtype=torch.long)

    def __len__(self): return len(self.features)
    
    def __getitem__(self, idx):
        # Returns: (Features, Speedup_Condition, Sequence_Target)
        return (
            torch.tensor(self.features[idx], dtype=torch.float32), 
            torch.tensor([self.targets[idx]], dtype=torch.float32), # Shape [1]
            self.tokenize(self.sequences[idx])
        )

def load_split_list(filename):
    path = os.path.join(SPLIT_DIR, filename)
    with open(path, 'r') as f:
        return {data_utils.normalize_name(l.strip()) for l in f if l.strip()}

def main():
    print(f"🧪 STARTING EXPERIMENTAL TRAINING (DT) on {DEVICE}")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load Data
    full_df = data_utils.load_fused_dataset(FEATURES_FILE, LABELS_FILE)
    full_df['key'] = full_df['benchmark_name'].apply(data_utils.normalize_name)
    
    train_keys = load_split_list("train_benchmarks.txt")
    train_df = full_df[full_df['key'].isin(train_keys)].reset_index(drop=True)
    
    # Validation Fallback
    train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=42)
    
    print(f"   Train: {len(train_df)} | Val: {len(val_df)}")

    with open(VOCAB_FILE, 'r') as f: vocab = json.load(f)

    # Datasets
    train_ds = ConditionalDataset(train_df, vocab)
    val_ds = ConditionalDataset(val_df, vocab, scaler=train_ds.scaler)
    
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE)

    # Init Conditional Model
    model = ConditionalCompilerPolicy(
        input_dim=train_ds.feature_dim,
        vocab_size=len(vocab),
        hidden_dim=HIDDEN_DIM, dec_layers=LAYERS, heads=HEADS, dropout=0.1
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab["<PAD>"])

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for x, target_speedup, y in train_loader:
            x, target_speedup, y = x.to(DEVICE), target_speedup.to(DEVICE), y.to(DEVICE)
            
            y_in = y[:, :-1]
            y_out = y[:, 1:]
            
            # PASS TARGET SPEEDUP TO MODEL
            out = model(features=x, target_speedup=target_speedup, target_seq=y_in)
            
            loss = criterion(out.reshape(-1, len(vocab)), y_out.reshape(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Val
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, target_speedup, y in val_loader:
                x, target_speedup, y = x.to(DEVICE), target_speedup.to(DEVICE), y.to(DEVICE)
                out = model(features=x, target_speedup=target_speedup, target_seq=y[:, :-1])
                val_loss += criterion(out.reshape(-1, len(vocab)), y[:, 1:].reshape(-1)).item()

        avg_train = total_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1:02d} | Train: {avg_train:.4f} | Val: {avg_val:.4f}")
        
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    # Save Artifacts
    with open(ARTIFACTS_PATH, "wb") as f:
        pickle.dump({
            "scaler_mean": train_ds.scaler.mean_.astype(np.float32),
            "scaler_scale": train_ds.scaler.scale_.astype(np.float32),
            "vocab": vocab,
            "input_dim": train_ds.feature_dim
        }, f)
        
    print("✅ Experimental Training Complete.")

if __name__ == "__main__":
    main()
