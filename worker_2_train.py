import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
import pickle
import pandas as pd
import numpy as np
import argparse
import signal
from torch.utils.data import Dataset, DataLoader

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(RL_DIR)

import data_utils
from RL_GAT2T.final_model import ConditionalCompilerPolicy 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= DATASETS =================
class RLDataset(Dataset):
    def __init__(self, dataframe, vocab, scaler_mean, scaler_scale):
        self.vocab = vocab
        meta_cols = ['benchmark_name', 'opt_sequence', 'speedup', 'reward', 'iteration', 'source', 'key', 'source_path', 'local_path', 'original_path']
        feat_cols = [c for c in dataframe.columns if c not in meta_cols and not c.startswith('Unnamed')]
        
        raw_features = dataframe[feat_cols].values
        raw_features = pd.to_numeric(raw_features.flatten(), errors='coerce').reshape(raw_features.shape)
        raw_features = np.nan_to_num(raw_features).astype(np.float32)
        
        # Scale
        if raw_features.shape[1] != scaler_mean.shape[0]:
            # Handle mismatch via truncation/padding
            target = scaler_mean.shape[0]
            if raw_features.shape[1] > target: raw_features = raw_features[:, :target]
            else: raw_features = np.hstack([raw_features, np.zeros((raw_features.shape[0], target - raw_features.shape[1]))])

        self.features = (raw_features - scaler_mean) / scaler_scale
        self.features = self.features.astype(np.float32)
        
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

    def __len__(self): return len(self.features)
    def __getitem__(self, idx):
        return (torch.tensor(self.features[idx]), self.tokenize(self.sequences[idx]), 
                torch.tensor(self.rewards[idx]), torch.tensor([self.speedups[idx]]))

class RegressorDataset(Dataset):
    def __init__(self, dataframe, scaler_mean, scaler_scale):
        # Similar feature logic
        meta_cols = ['benchmark_name', 'opt_sequence', 'speedup', 'reward', 'iteration', 'source', 'key', 'source_path', 'local_path', 'original_path']
        feat_cols = [c for c in dataframe.columns if c not in meta_cols and not c.startswith('Unnamed')]
        
        raw = dataframe[feat_cols].values
        raw = pd.to_numeric(raw.flatten(), errors='coerce').reshape(raw.shape)
        raw = np.nan_to_num(raw).astype(np.float32)
        
        if raw.shape[1] > scaler_mean.shape[0]: raw = raw[:, :scaler_mean.shape[0]]
        elif raw.shape[1] < scaler_mean.shape[0]: 
            raw = np.hstack([raw, np.zeros((raw.shape[0], scaler_mean.shape[0] - raw.shape[1]))])

        self.features = ((raw - scaler_mean) / scaler_scale).astype(np.float32)
        # Target: Log Speedup (Better distribution for regression)
        self.targets = np.log(dataframe['speedup'].values.astype(np.float32))

    def __len__(self): return len(self.features)
    def __getitem__(self, idx):
        return torch.tensor(self.features[idx]), torch.tensor([self.targets[idx]])

# ================= MODELS =================
class SpeedupRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1) # Predicts Log(Speedup)
        )
    def forward(self, x): return self.net(x)

def reward_weighted_loss(logits, targets, rewards, pad_idx):
    B, T, V = logits.shape
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    mask = (targets != pad_idx).float()
    seq_log_prob = (token_log_probs * mask).sum(dim=1)
    return - (rewards * seq_log_prob).mean()

# ================= TRAINING ROUTINES =================
def train_regressor(dataset, input_dim, output_path):
    print("\n📈 TRAINING REGRESSOR")
    loader = DataLoader(dataset, batch_size=512, shuffle=True)
    model = SpeedupRegressor(input_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Train until low loss
    for epoch in range(100):
        total_loss = 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch+1) % 20 == 0:
            print(f"   Ep {epoch+1}: MSE Loss = {total_loss/len(loader):.5f}")
            
    # Quick Test
    model.eval()
    with torch.no_grad():
        sample_x, sample_y = dataset[0]
        pred = model(sample_x.unsqueeze(0).to(DEVICE)).item()
        print(f"   Sanity Check: True={np.exp(sample_y.item()):.2f}x, Pred={np.exp(pred):.2f}x")
        
    torch.save(model.state_dict(), output_path)
    print(f"   ✅ Saved Regressor: {os.path.basename(output_path)}")

def train_rl_model(dataset, prev_model_path, output_path, epochs, vocab_size, input_dim, auto_stop=False):
    print(f"\n🧠 TRAINING RL POLICY ({epochs} epochs, AutoStop={auto_stop})")
    
    loader = DataLoader(dataset, batch_size=265, shuffle=True)
    model = ConditionalCompilerPolicy(
        input_dim=input_dim, vocab_size=vocab_size,
        hidden_dim=256, dec_layers=4, heads=8, dropout=0.1
    ).to(DEVICE)
    
    try:
        model.load_state_dict(torch.load(prev_model_path, map_location=DEVICE))
    except:
        print("   ⚠️ Parent model load failed. Training from scratch.")

    optimizer = optim.AdamW(model.parameters(), lr=1e-5)
    
    best_loss = float('inf')
    patience = 50
    stagnation = 0
    
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0
        for x, y, r, spd in loader:
            x, y, r, spd = x.to(DEVICE), y.to(DEVICE), r.to(DEVICE), spd.to(DEVICE)
            y_in, y_target = y[:, :-1], y[:, 1:]
            
            logits = model(features=x, target_speedup=spd, target_seq=y_in)
            loss = reward_weighted_loss(logits, y_target, r, 0)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(loader)
        
        if (epoch+1) % 10 == 0:
            print(f"   Ep {epoch+1}: Loss = {avg_loss:.4f}")
            
        # Auto-Stop Logic
        if auto_stop:
            if avg_loss < best_loss - 0.001:
                best_loss = avg_loss
                stagnation = 0
                torch.save(model.state_dict(), output_path) # Save checkpoint
            else:
                stagnation += 1
                if stagnation >= patience:
                    print(f"   🛑 Stopping early at epoch {epoch+1} (Stagnation)")
                    break
                    
    if not auto_stop:
        torch.save(model.state_dict(), output_path)
    
    print(f"   ✅ Saved Model: {os.path.basename(output_path)}")


# ================= GLOBAL STATE FOR CTRL-C =================
CURRENT_MODEL = None
OUTPUT_PATH_LONG = None

def signal_handler(sig, frame):
    print("\n\n🛑 INTERRUPT RECEIVED (Ctrl+C)")
    if CURRENT_MODEL and OUTPUT_PATH_LONG:
        print(f"   💾 Saving Emergency Checkpoint to: {OUTPUT_PATH_LONG}")
        torch.save(CURRENT_MODEL.state_dict(), OUTPUT_PATH_LONG)
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# ================= UNIFIED TRAINER =================
def train_unified(dataset, prev_model_path, path_short, path_long, vocab_size, input_dim):
    print(f"\n🧠 TRAINING UNIFIED RL POLICY (Max 500 Epochs)")
    
    global CURRENT_MODEL, OUTPUT_PATH_LONG
    OUTPUT_PATH_LONG = path_long
    
    loader = DataLoader(dataset, batch_size=512, shuffle=True) # Optimized Batch Size
    
    model = ConditionalCompilerPolicy(
        input_dim=input_dim, vocab_size=vocab_size,
        hidden_dim=256, dec_layers=4, heads=8, dropout=0.1
    ).to(DEVICE)
    CURRENT_MODEL = model
    
    try:
        model.load_state_dict(torch.load(prev_model_path, map_location=DEVICE))
        print("   Loaded parent weights.")
    except:
        print("   ⚠️ Parent model load failed. Training from scratch.")

    optimizer = optim.AdamW(model.parameters(), lr=1e-5)
    
    # Auto-Stop Params
    best_loss = float('inf')
    patience = 50
    stagnation = 0
    min_delta = 0.005 # Stricter
    
    model.train()
    
    for epoch in range(1, 501):
        epoch_loss = 0
        for x, y, r, spd in loader:
            x, y, r, spd = x.to(DEVICE), y.to(DEVICE), r.to(DEVICE), spd.to(DEVICE)
            y_in, y_target = y[:, :-1], y[:, 1:]
            
            logits = model(features=x, target_speedup=spd, target_seq=y_in)
            loss = reward_weighted_loss(logits, y_target, r, 0)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(loader)
        
        if epoch % 10 == 0:
            print(f"   Ep {epoch}: Loss = {avg_loss:.4f}")
            
        # CHECKPOINT: Short Model
        if epoch == 100:
            torch.save(model.state_dict(), path_short)
            print(f"   💾 Checkpoint: {os.path.basename(path_short)}")
            
        # AUTO-STOP LOGIC
        if avg_loss < best_loss - min_delta:
            best_loss = avg_loss
            stagnation = 0
            # We save 'best so far' to long path
            torch.save(model.state_dict(), path_long)
        else:
            stagnation += 1
            if stagnation >= patience and epoch > 150:
                print(f"   🛑 Stopping early at epoch {epoch} (Loss stuck at {avg_loss:.4f})")
                break
    
    # Final Save (if not triggered by early stop update)
    torch.save(model.state_dict(), path_long)
    print(f"   ✅ Training Finished.")



# ================= MAIN =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True)
    parser.add_argument("--prev_iter", required=True)
    args = parser.parse_args()

    # Files
    data_file = os.path.join(CURRENT_DIR, "data", f"rl_data_cumulative_{args.iter}.csv")
    features_file = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
    artifacts_path = os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl")
    
    # Outputs
    reg_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_regressor.pth")
    short_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_short.pth")
    long_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_long.pth")
    
    prev_model = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.prev_iter}_best.pth")
    if not os.path.exists(prev_model):
        # Fallback if coming from i0 init
        prev_model = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.prev_iter}_final.pth")

    # Load Data
    print("📂 PREPARING DATASETS...")
    with open(artifacts_path, "rb") as f: art = pickle.load(f)
    df_rl = pd.read_csv(data_file)
    df_feat = pd.read_csv(features_file)
    
    # Merge
    df_rl['key'] = df_rl['benchmark_name'].apply(data_utils.normalize_name)
    df_feat['key'] = df_feat['benchmark_name'].apply(data_utils.normalize_name)
    df = pd.merge(df_rl, df_feat, on='key', suffixes=('', '_f'))
    
    # Datasets
    reg_ds = RegressorDataset(df, art['scaler_mean'], art['scaler_scale'])
    rl_ds = RLDataset(df, art['vocab'], art['scaler_mean'], art['scaler_scale'])
    
    # 1. Train Regressor
    train_regressor(reg_ds, art['input_dim'], reg_path)
    
    # 4. Unified Training
    train_unified(rl_ds, prev_model, short_path, long_path, len(art['vocab']), art['input_dim'])

if __name__ == "__main__":
    main()
