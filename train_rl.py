import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import json
import os
import sys
import pickle
import glob

# Import shared helpers
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
import data_utils
from model import HybridTransformer

# ================= CONFIGURATION =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

# Hyperparameters (Must match i0)
BATCH_SIZE = 16
ACCUMULATION_STEPS = 4  # Lower for stability in RL
LEARNING_RATE = 1e-5    # Lower LR for fine-tuning
EPOCHS = 5              # Short epochs per iteration
WINDOW_SIZE = 3         # Keep last 3 iterations + i0

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ================= RL DATASET =================
class RLDataset(Dataset):
    def __init__(self, dataframe, vocab, scaler_mean, scaler_scale):
        self.vocab = vocab
        self.scaler_mean = scaler_mean
        self.scaler_scale = scaler_scale

        # Features
        feat_cols = [c for c in dataframe.columns if c.startswith('gnn_') or c.startswith('embed_') or c.isdigit()] # Adjust based on actual col names
        # Fallback: drop metadata
        meta = ['benchmark_name', 'opt_sequence', 'speedup', 'reward', 'iteration', 'key']
        feat_cols = [c for c in dataframe.columns if c not in meta]
        
        raw_x = dataframe[feat_cols].values.astype(np.float32)
        raw_x = np.nan_to_num(raw_x)
        self.features = (raw_x - self.scaler_mean) / self.scaler_scale

        self.sequences = dataframe['opt_sequence'].values
        self.rewards = dataframe['reward'].values.astype(np.float32)

    def tokenize(self, seq):
        toks = [self.vocab["<SOS>"]]
        if pd.notna(seq):
            for op in str(seq).split(','):
                op = op.strip()
                if op in self.vocab:
                    toks.append(self.vocab[op])
        toks.append(self.vocab["<EOS>"])
        
        # Pad
        if len(toks) < 25:
            toks += [self.vocab["<PAD>"]] * (25 - len(toks))
        return torch.tensor(toks[:25], dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.features[idx], dtype=torch.float32),
            self.tokenize(self.sequences[idx]),
            torch.tensor(self.rewards[idx], dtype=torch.float32)
        )

# ================= BUFFER MANAGEMENT =================
def load_experience_buffer(current_iter_idx):
    """
    Loads i0 data + last K iterations.
    Prunes duplicates and keeps highest reward for same (benchmark, sequence).
    """
    print(f"--- Loading Experience Buffer (Window: i0 + last {WINDOW_SIZE}) ---")
    
    # 1. Load i0 (Golden Data)
    df_i0 = data_utils.load_fused_dataset(
        os.path.join(DATA_DIR, "features.csv"),
        os.path.join(DATA_DIR, "initial_labels.csv")
    )
    df_i0['iteration'] = 0
    df_i0['reward'] = df_i0['speedup'] - 1.0
    
    buffer_dfs = [df_i0]
    
    # 2. Load RL Iterations (i1 ... current-1)
    # Assumes cloud results are saved as: RL/data/rl_history/iter_X.csv
    history_dir = os.path.join(os.path.dirname(DATA_DIR), "rl_history")
    
    start_idx = max(1, current_iter_idx - WINDOW_SIZE)
    for i in range(start_idx, current_iter_idx):
        path = os.path.join(history_dir, f"iter_{i}.csv")
        if os.path.exists(path):
            print(f"  Loading Iteration {i}: {path}")
            df_iter = data_utils.load_fused_dataset(os.path.join(DATA_DIR, "features.csv"), path)
            df_iter['iteration'] = i
            # Ensure reward exists
            if 'reward' not in df_iter.columns:
                df_iter['reward'] = df_iter['speedup'] - 1.0
            buffer_dfs.append(df_iter)
            
    # 3. Combine
    full_df = pd.concat(buffer_dfs, ignore_index=True)
    
    # 4. Prune: Sort by reward desc, drop duplicates on (benchmark, sequence)
    before = len(full_df)
    full_df = full_df.sort_values(by='reward', ascending=False)
    full_df = full_df.drop_duplicates(subset=['benchmark_name', 'opt_sequence'], keep='first')
    print(f"  Buffer Stats: {before} -> {len(full_df)} samples (Pruned duplicates).")
    
    return full_df

# ================= TRAIN LOOP =================
def train_iteration(iteration_id):
    # Load Artifacts
    with open(os.path.join(SAVED_MODELS_DIR, "i0_artifacts.pkl"), "rb") as f:
        artifacts = pickle.load(f)
    
    vocab = artifacts['vocab']
    
    # Load Data
    df = load_experience_buffer(iteration_id)
    
    # Filter for Train Split
    train_keys = set(line.strip() for line in open(os.path.join(DATA_DIR, "splits/train_benchmarks.txt")))
    df['key'] = df['benchmark_name'].apply(data_utils.normalize_name)
    df = df[df['key'].isin(train_keys)]
    
    dataset = RLDataset(df, vocab, artifacts['scaler_mean'], artifacts['scaler_scale'])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Load Model (Warm start from i0 or previous)
    model = HybridTransformer(
        input_dim=artifacts['input_dim'],
        vocab_size=len(vocab),
        hidden_dim=384, dec_layers=6, heads=6, dropout=0.2, max_len=25
    ).to(DEVICE)
    
    # Always load i0 weights first to ensure architecture match, then try loading latest
    # Actually, we should load the BEST model from previous iteration
    prev_model_path = os.path.join(SAVED_MODELS_DIR, f"GAT2T_i{iteration_id-1}.pth")
    if not os.path.exists(prev_model_path):
        prev_model_path = os.path.join(SAVED_MODELS_DIR, "GAT2T_i0.pth")
    
    print(f"  Initializing weights from: {prev_model_path}")
    model.load_state_dict(torch.load(prev_model_path))
    model.train()
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"--- Starting RL Training i{iteration_id} for {EPOCHS} epochs ---")
    
    for epoch in range(EPOCHS):
        total_loss = 0
        optimizer.zero_grad()
        
        for i, (x, y_seq, reward) in enumerate(loader):
            x, y_seq, reward = x.to(DEVICE), y_seq.to(DEVICE), reward.to(DEVICE)
            
            y_in = y_seq[:, :-1]
            y_out = y_seq[:, 1:]
            
            # Forward
            logits = model(x, y_in) # [B, T, Vocab]
            
            # Loss Calculation (REINFORCE / Reward Weighted)
            # CE Loss per token, no reduction yet
            ce_loss = nn.CrossEntropyLoss(reduction='none', ignore_index=vocab["<PAD>"])(
                logits.reshape(-1, len(vocab)), 
                y_out.reshape(-1)
            )
            ce_loss = ce_loss.view(x.size(0), -1).sum(dim=1) # Sum over sequence -> [Batch]
            
            # Weighted Loss: -Reward * log_prob (approx via CE)
            # If Reward is negative, Loss becomes positive (punish)
            # If Reward is positive, Loss becomes negative (reinforce)
            weighted_loss = (ce_loss * -reward).mean()
            
            (weighted_loss / ACCUMULATION_STEPS).backward()
            
            if (i + 1) % ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
                
            total_loss += weighted_loss.item()
            
        print(f"  Epoch {epoch+1}/{EPOCHS} | Avg Weighted Loss: {total_loss/len(loader):.4f}")
        
    # Save
    save_path = os.path.join(SAVED_MODELS_DIR, f"GAT2T_i{iteration_id}.pth")
    torch.save(model.state_dict(), save_path)
    print(f"  Model saved to {save_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python train_rl.py <iteration_number>")
        sys.exit(1)
    train_iteration(int(sys.argv[1]))