import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import os
import pickle

class RLDataset(Dataset):
    def __init__(self, dataframe, vocab, scaler_mean, scaler_scale):
        self.vocab = vocab
        
        # 1. Features
        # We need to drop metadata columns to get pure features
        meta_cols = ['benchmark_name', 'opt_sequence', 'speedup', 'reward', 'iteration', 'source']
        # Also drop any merge artifacts if they exist
        feat_cols = [c for c in dataframe.columns if c not in meta_cols and not c.startswith('Unnamed')]
        
        raw_features = dataframe[feat_cols].values
        raw_features = pd.to_numeric(raw_features.flatten(), errors='coerce').reshape(raw_features.shape)
        raw_features = np.nan_to_num(raw_features).astype(np.float32)
        
        # 2. Apply Fixed Scaler (From i0 Artifacts)
        # CRITICAL: We DO NOT fit a new scaler. We must view the world through i0's eyes.
        self.features = (raw_features - scaler_mean) / scaler_scale
        self.features = self.features.astype(np.float32)
        
        # 3. Targets
        self.sequences = dataframe['opt_sequence'].values
        self.rewards = dataframe['reward'].values.astype(np.float32)

    def tokenize(self, seq):
        toks = [self.vocab["<SOS>"]]
        if pd.notna(seq):
            for op in str(seq).split(','):
                raw_op = op.strip()
                if raw_op in self.vocab: toks.append(self.vocab[raw_op])
                elif f"-{raw_op}" in self.vocab: toks.append(self.vocab[f"-{raw_op}"])
                elif raw_op.lstrip('-') in self.vocab: toks.append(self.vocab[raw_op.lstrip('-')])
        toks.append(self.vocab["<EOS>"])
        
        # Pad to max len (25)
        max_len = 25
        if len(toks) < max_len:
            toks += [self.vocab["<PAD>"]] * (max_len - len(toks))
        return torch.tensor(toks[:max_len], dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.features[idx]),   # X
            self.tokenize(self.sequences[idx]), # Y (Sequence)
            torch.tensor(self.rewards[idx])     # R (Weight)
        )

def load_rl_data(csv_path, artifacts_path, batch_size=32):
    print(f"   📂 Loading RL Data: {os.path.basename(csv_path)}")
    
    if not os.path.exists(csv_path):
        print(f"❌ Data file not found: {csv_path}")
        return None

    # Load Data
    df = pd.read_csv(csv_path)
    
    # Load Artifacts (Vocab + Scaler)
    with open(artifacts_path, "rb") as f:
        artifacts = pickle.load(f)
        
    vocab = artifacts['vocab']
    mean = artifacts['scaler_mean']
    scale = artifacts['scaler_scale']
    
    # Create Dataset
    ds = RLDataset(df, vocab, mean, scale)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    
    print(f"   ✅ Loaded {len(ds)} samples.")
    return loader, artifacts['input_dim']
