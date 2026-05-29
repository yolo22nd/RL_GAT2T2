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

# ================= SETUP PATHS =================
current_dir = os.path.dirname(os.path.abspath(__file__))
rl_dir = os.path.dirname(current_dir)
if rl_dir not in sys.path:
    sys.path.append(rl_dir)

try:
    import data_utils
except ImportError:
    print(f"❌ CRITICAL ERROR: Could not import 'data_utils'.")
    sys.exit(1)

from RL_GAT2T.final_model import CompilerPolicy

# ================= CONFIGURATION =================
DATA_DIR = os.path.join(current_dir, "data")
SPLIT_DIR = os.path.join(DATA_DIR, "splits")

FEATURES_FILE = os.path.join(DATA_DIR, "features_clean.csv")
LABELS_FILE = os.path.join(DATA_DIR, "i0_labels_complete.csv") # <-- UPDATED
VOCAB_FILE = os.path.join(DATA_DIR, "vocab.json")

SAVE_DIR = os.path.join(current_dir, "saved_models")
MODEL_SAVE_PATH = os.path.join(SAVE_DIR, "GAT2T_i0.pth")
ARTIFACTS_PATH = os.path.join(SAVE_DIR, "i0_artifacts.pkl")

# Hyperparameters
BATCH_SIZE = 32
ACCUMULATION_STEPS = 1
EPOCHS = 100
LEARNING_RATE = 0.0005
HIDDEN_DIM = 256
LAYERS = 4
HEADS = 8
MAX_SEQ_LEN = 25
DROPOUT = 0.1

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ================= DATASET =================
class CompilerDataset(Dataset):
    def __init__(self, dataframe, vocab, scaler=None):
        self.vocab = vocab
        meta_cols = ['benchmark_name', 'opt_sequence', 'speedup', 'runtime', 'generations', 'source_path', 'merge_key', 'key', 'local_path', 'original_path']
        feat_cols = [c for c in dataframe.columns if c not in meta_cols]
        
        raw_features = dataframe[feat_cols].values
        raw_features = pd.to_numeric(raw_features.flatten(), errors='coerce').reshape(raw_features.shape)
        raw_features = np.nan_to_num(raw_features).astype(np.float32)

        self.feature_dim = raw_features.shape[1]

        if len(raw_features) == 0:
            raise ValueError("Dataset is empty!")

        if scaler is None:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(raw_features)
        else:
            self.scaler = scaler
            self.features = self.scaler.transform(raw_features)

        self.features = self.features.astype(np.float32)
        self.sequences = dataframe['opt_sequence'].values

    def tokenize(self, seq):
        toks = [self.vocab["<SOS>"]]
        if pd.notna(seq):
            for op in str(seq).split(','):
                raw_op = op.strip()
                if raw_op in self.vocab: toks.append(self.vocab[raw_op])
                elif f"-{raw_op}" in self.vocab: toks.append(self.vocab[f"-{raw_op}"])
                elif raw_op.lstrip('-') in self.vocab: toks.append(self.vocab[raw_op.lstrip('-')])
        toks.append(self.vocab["<EOS>"])
        if len(toks) < MAX_SEQ_LEN: toks += [self.vocab["<PAD>"]] * (MAX_SEQ_LEN - len(toks))
        return torch.tensor(toks[:MAX_SEQ_LEN], dtype=torch.long)

    def __len__(self): return len(self.features)
    def __getitem__(self, idx): return (torch.tensor(self.features[idx], dtype=torch.float32), self.tokenize(self.sequences[idx]))

# ================= UTILS =================
def load_split_list(filename):
    path = os.path.join(SPLIT_DIR, filename)
    with open(path, 'r') as f:
        return {data_utils.normalize_name(l.strip()) for l in f if l.strip()}

# ================= MAIN =================
def main():
    print(f"🚀 STARTING i0 TRAINING (Medium Config) on {DEVICE}")
    os.makedirs(SAVE_DIR, exist_ok=True)

    if not os.path.exists(LABELS_FILE):
        print("❌ Labels file missing. Run prepare_i0_data.py first!")
        return

    full_df = data_utils.load_fused_dataset(FEATURES_FILE, LABELS_FILE)
    full_df['key'] = full_df['benchmark_name'].apply(data_utils.normalize_name)

    # Load Global Splits
    train_keys = load_split_list("train_benchmarks.txt")
    val_keys = load_split_list("val_benchmarks.txt")

    train_df = full_df[full_df['key'].isin(train_keys)].reset_index(drop=True)
    val_df = full_df[full_df['key'].isin(val_keys)].reset_index(drop=True)

    # --- VALIDATION FALLBACK LOGIC ---
    if len(val_df) < 5:
        print(f"⚠️ WARNING: Global split left Validation empty/small ({len(val_df)}).")
        print("   -> Performing local fallback split (10%) on training data.")
        
        # Split train_df into local train/val
        if len(train_df) > 10:
            train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=42)
        else:
            print("❌ CRITICAL: Not enough data to split. Aborting.")
            return

    print(f"   Training Samples: {len(train_df)}")
    print(f"   Validation Samples: {len(val_df)}")

    with open(VOCAB_FILE, 'r') as f: vocab = json.load(f)

    train_ds = CompilerDataset(train_df, vocab)
    val_ds = CompilerDataset(val_df, vocab, scaler=train_ds.scaler)

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE)

    model = CompilerPolicy(
        input_dim=train_ds.feature_dim,
        vocab_size=len(vocab),
        hidden_dim=HIDDEN_DIM,
        dec_layers=LAYERS,
        heads=HEADS,
        dropout=DROPOUT,
        max_len=MAX_SEQ_LEN
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab["<PAD>"])

    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        optimizer.zero_grad()

        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(features=x, target_seq=y[:, :-1])
            loss = criterion(out.reshape(-1, len(vocab)), y[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(features=x, target_seq=y[:, :-1])
                val_loss += criterion(out.reshape(-1, len(vocab)), y[:, 1:].reshape(-1)).item()

        avg_train = total_loss / len(train_loader)
        avg_val = val_loss / len(val_loader) if len(val_loader) > 0 else 0

        print(f"Epoch {epoch+1:02d} | Train: {avg_train:.4f} | Val: {avg_val:.4f}")

        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"   💾 Saved Best (Val: {best_loss:.4f})")

    with open(ARTIFACTS_PATH, "wb") as f:
        pickle.dump({
            "scaler_mean": train_ds.scaler.mean_.astype(np.float32),
            "scaler_scale": train_ds.scaler.scale_.astype(np.float32),
            "vocab": vocab,
            "input_dim": train_ds.feature_dim
        }, f)

    FINAL_MODEL_PATH = os.path.join(SAVE_DIR, "GAT2T_i0_final.pth")
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    print(f"   💾 Saved Final Model to {FINAL_MODEL_PATH}")

    print("\n✅ Training Complete.")

if __name__ == "__main__":
    main()