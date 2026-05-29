import json
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
import pickle
import pandas as pd
import numpy as np
import argparse
import xgboost as xgb
import signal
from torch.utils.data import Dataset, DataLoader


# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(RL_DIR)

import data_utils
from final_model_v2 import CompilerPolicyV2 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= GLOBAL STATE =================
CURRENT_MODEL = None
EMERGENCY_PATH = None

def signal_handler(sig, frame):
    print("\n\n🛑 INTERRUPT RECEIVED (Ctrl+C)")
    if CURRENT_MODEL and EMERGENCY_PATH:
        print(f"   💾 Saving Emergency Checkpoint to: {EMERGENCY_PATH}")
        torch.save(CURRENT_MODEL.state_dict(), EMERGENCY_PATH)
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# ================= DATASETS =================
class RLDatasetV2(Dataset):
    def __init__(self, dataframe, vocab):
        self.vocab = vocab
        self.gnn = dataframe.filter(like='gnn_').values.astype(np.float32)
        self.sem = dataframe.filter(like='embed_').values.astype(np.float32)
        
        meta_cols = ['benchmark_name', 'opt_sequence', 'speedup', 'reward', 'iteration', 'source', 'key', 'source_path', 'local_path', 'original_path']
        exclude = meta_cols + list(dataframe.filter(like='gnn_').columns) + list(dataframe.filter(like='embed_').columns)
        self.stat = dataframe.drop(columns=exclude, errors='ignore').select_dtypes(include=[np.number]).values.astype(np.float32)
        
        self.sequences = dataframe['opt_sequence'].values
        self.rewards = dataframe['reward'].values.astype(np.float32)
        self.speedups = dataframe['speedup'].values.astype(np.float32)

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

    def __len__(self): return len(self.gnn)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.gnn[idx]),
            torch.tensor(self.sem[idx]),
            torch.tensor(self.stat[idx]),
            self.tokenize(self.sequences[idx]), 
            torch.tensor(self.rewards[idx]),    
            torch.tensor([self.speedups[idx]])  
        )

def reward_weighted_loss(logits, targets, rewards, pad_idx):
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    mask = (targets != pad_idx).float()
    seq_log_prob = (token_log_probs * mask).sum(dim=1)
    return - (rewards * seq_log_prob).mean()

def load_split_list(filename):
    path = os.path.join(CURRENT_DIR, "data", "splits", filename)
    with open(path, 'r') as f:
        return {data_utils.normalize_name(l.strip()) for l in f if l.strip()}

# ================= MAIN =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True)
    parser.add_argument("--prev_iter", required=True)
    args = parser.parse_args()
    
    print(f"🚀 TRAINING V2 (XGBoost + Transformer): {args.prev_iter} -> {args.iter}")
    
    # Files
    data_file = os.path.join(CURRENT_DIR, "data", f"rl_data_cumulative_{args.iter}.csv")
    features_file = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
    vocab_file = os.path.join(CURRENT_DIR, "data", "vocab.json")
    
    # Outputs
    xgb_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_xgb.json")
    
    path_50   = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_50.pth")
    path_100  = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_100.pth")
    path_300  = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_300.pth")
    path_600  = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_600.pth")
    path_1300 = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_1300.pth")
    
    # Set global for signal handler
    global EMERGENCY_PATH
    EMERGENCY_PATH = path_1300 

    # 1. Load Data
    print("📂 Loading Data...")
    df_rl = pd.read_csv(data_file)
    df_feat = pd.read_csv(features_file)
    
    df_rl['key'] = df_rl['benchmark_name'].apply(data_utils.normalize_name)
    df_feat['key'] = df_feat['benchmark_name'].apply(data_utils.normalize_name)
    df = pd.merge(df_rl, df_feat, on='key', suffixes=('', '_f'))
    
    train_keys = load_split_list("train_benchmarks.txt")
    df_train = df[df['key'].isin(train_keys)].copy()
    
    print(f"   Total Training Samples: {len(df_train)}")

    # 2. Train XGBoost (Regressor)
    print("📈 Training XGBoost Regressor...")
    df_reg = df_train[df_train['speedup'] > 1.02].copy()
    
    def custom_asymmetric_objective(y_true, y_pred):
        diff = y_pred - y_true
        alpha = 5.0 
        grad = np.where(diff < 0, alpha * diff, diff)
        hess = np.where(diff < 0, alpha, 1.0)
        return grad, hess
        
    meta_cols = ['benchmark_name', 'opt_sequence', 'speedup', 'reward', 'iteration', 'source', 'key', 'source_path', 'local_path', 'original_path']
    exclude = meta_cols + [c for c in df.columns if c.startswith('Unnamed')]
    feat_cols = [c for c in df.columns if c not in exclude]
    
    X = df_reg[feat_cols].values
    X = pd.to_numeric(X.flatten(), errors='coerce').reshape(X.shape)
    y = np.log(df_reg['speedup'].values.astype(np.float32))
    
    xgb_model = xgb.XGBRegressor(objective=custom_asymmetric_objective, n_estimators=1000, learning_rate=0.03, max_depth=8, n_jobs=-1)
    xgb_model.fit(X, y)
    xgb_model.save_model(xgb_path)
    print(f"   ✅ Saved XGBoost.")

    # 3. Train Transformer V2
    print("🧠 Training Transformer V2...")
    with open(vocab_file, 'r') as f: vocab = json.load(f)
    ds = RLDatasetV2(df_train, vocab)
    loader = DataLoader(ds, batch_size=512, shuffle=True)
    
    prev_model_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.prev_iter}_best.pth")
    if os.path.exists(prev_model_path):
        try: 
            # Strict=False allows partial loading if sizes change slightly
            model.load_state_dict(torch.load(prev_model_path, map_location=DEVICE), strict=False)
            print(f"   🔄 Loaded parent weights: {args.prev_iter}")
        except Exception as e: 
            print(f"   ⚠️ Could not load parent: {e}. Starting fresh.")


    model = CompilerPolicyV2(vocab_size=len(vocab), hidden_dim=256, dec_layers=4, heads=8, dropout=0.2).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-5)
    
    # Load Parent Model if exists (Iterative)
    # prev_model_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.prev_iter}_best.pth")
    # if os.path.exists(prev_model_path):
    #     try: 
    #         model.load_state_dict(torch.load(prev_model_path, map_location=DEVICE))
    #         print(f"   Loaded parent: {args.prev_iter}")
    #     except: print("   ⚠️ Could not load parent (Architecture change?). Starting fresh.")
    
    global CURRENT_MODEL
    CURRENT_MODEL = model
    
    # Early Stopping Logic
    best_loss = float('inf')
    stagnation = 0
    patience = 50
    min_delta = 0.001
    
    for epoch in range(1, 1301):  # 1300 Epochs
        epoch_loss = 0
        for gnn, sem, stat, y, r, spd in loader:
            gnn, sem, stat = gnn.to(DEVICE), sem.to(DEVICE), stat.to(DEVICE)
            y, r, spd = y.to(DEVICE), r.to(DEVICE), spd.to(DEVICE)
            y_in, y_target = y[:, :-1], y[:, 1:]
            
            logits = model(gnn, sem, stat, spd, y_in)
            loss = reward_weighted_loss(logits, y_target, r, 0)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(loader)
        
        if epoch % 10 == 0:
            print(f"   Ep {epoch}: Loss={avg_loss:.4f}")
            
        if epoch == 50:
            torch.save(model.state_dict(), path_50)
            print("      💾 Saved 50 Epoch Model")

        if epoch == 100:
            torch.save(model.state_dict(), path_100)
            print("      💾 Saved 100 Epoch Model")

        if epoch == 300:
            torch.save(model.state_dict(), path_300)
            print("      💾 Saved 300 Epoch Model")

        if epoch == 600:
            torch.save(model.state_dict(), path_600)
            print("      💾 Saved 600 Epoch Model")

        if epoch == 1300:
            torch.save(model.state_dict(), path_1300)
            print("      💾 Saved 1300 Epoch Model")

        # AUTO-STOP (Loss-based)
        if avg_loss < best_loss - min_delta:
            best_loss = avg_loss
            stagnation = 0
            # Save "Best So Far" as Long model temporarily
            torch.save(model.state_dict(), path_1300)
        else:
            stagnation += 1
            if stagnation >= patience and epoch > 200:
                print(f"   🛑 Stopping Early (Loss Stagnated at {avg_loss:.4f})")
                break

    # Final Save (Ensure Long exists)
    if not os.path.exists(path_1300):
        torch.save(model.state_dict(), path_1300)
        
    print(f"   ✅ Training Complete.")

if __name__ == "__main__":
    main()