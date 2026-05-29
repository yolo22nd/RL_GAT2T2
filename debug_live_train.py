import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
import pickle
import pandas as pd
import numpy as np
import shutil
import json
import subprocess
import statistics
import time
from torch.utils.data import Dataset, DataLoader

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

import data_utils
from RL_GAT2T.final_model_v2 import CompilerPolicyV2 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_DIR = os.path.expanduser("~/debug_live_train_area")
POLYBENCH_UTILS = os.path.join(FYP_ROOT, "compiler_space/polybench_full/utilities")

# Files
DATA_FILE = os.path.join(CURRENT_DIR, "data", "rl_data_cumulative_i2.csv") # Using i2 data for test
FEATURES_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
MANIFEST_FILE = os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv")
VOCAB_FILE = os.path.join(CURRENT_DIR, "data", "vocab.json")
SPLIT_DIR = os.path.join(CURRENT_DIR, "data", "splits")

# ================= DATASET =================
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

# ================= VALIDATION LOGIC =================
def run_compile(cmd):
    try:
        # Long timeout for compilation
        res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20.0)
        return res.returncode == 0
    except: return False

def run_exec(cmd):
    try:
        # Short timeout for execution, feed stdin
        res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, input=b"0\n"*1000, timeout=3.0)
        return res.returncode == 0
    except: return False

def live_validate(model, vocab, val_samples):
    model.eval()
    inv_vocab = {v: k for k, v in vocab.items()}
    speedups = []
    
    if os.path.exists(WORK_DIR): shutil.rmtree(WORK_DIR)
    os.makedirs(WORK_DIR)
    utils_dir = os.path.join(WORK_DIR, "utilities")
    if os.path.exists(POLYBENCH_UTILS): shutil.copytree(POLYBENCH_UTILS, utils_dir)
    
    # Pick 5 random files for quick debug
    sample_df = val_samples.sample(n=min(5, len(val_samples)))
    
    print(f"\n   🧪 Validating on {len(sample_df)} files...")
    
    for _, row in sample_df.iterrows():
        try:
            name = row['benchmark_name']
            c_path = row['local_path']
            if not os.path.exists(c_path): 
                print(f"      ❌ Missing source: {name}")
                continue
            
            # Prepare Inputs
            gnn = torch.tensor(row.filter(like='gnn_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
            sem = torch.tensor(row.filter(like='embed_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
            
            # Explicit Static Columns (Update this list if you added more)
            known_static_cols = [
                'max_loop_depth', 'total_loops', 'scev_predictable_count', 
                'cfg_num_blocks', 'cfg_dom_tree_depth', 'static_total_insts',
                'static_alloca', 'static_load', 'static_store', 'static_gep', 
                'static_branch', 'static_phi', 'static_call', 'static_fadd', 
                'static_fmul', 'static_icmp', 'static_switch', 'static_ret' 
            ]
            
            # Filter row for only these columns
            # Using intersection to be safe if some are missing
            valid_static = [c for c in known_static_cols if c in row.index]
            stat_values = row[valid_static].values.astype(np.float32)
            
            # Check dim
            if len(stat_values) != 18:
                print(f"      ⚠️ Stat Dim Mismatch: Found {len(stat_values)}, Expected 18")
                # Pad or truncate if absolutely necessary, but better to fix list
                if len(stat_values) < 18:
                    stat_values = np.pad(stat_values, (0, 18 - len(stat_values)))
            
            stat = torch.tensor(stat_values).unsqueeze(0).to(DEVICE)            
            # Prompt 1.5x
            target = torch.tensor([[1.5]], dtype=torch.float32).to(DEVICE) 
            
            with torch.no_grad():
                out = model(gnn, sem, stat, target)
                token_ids = out.argmax(2).squeeze().cpu().numpy()
            
            if token_ids.ndim == 0: token_ids = np.array([token_ids])
            seq = []
            for tid in token_ids:
                w = inv_vocab.get(tid.item(), "")
                if w in ["<SOS>", "<PAD>", "<EOS>"]: continue
                seq.append(w.lstrip('-'))
            
            if not seq: 
                print(f"      ⚠️ {name}: Empty Sequence")
                continue

            # Compile
            dest_c = os.path.join(WORK_DIR, f"{name}.c")
            shutil.copy(c_path, dest_c)
            
            exe_o3 = os.path.join(WORK_DIR, f"{name}_o3")
            inc = f"-I {utils_dir} -DPOLYBENCH_TIME" if "polybench" in c_path else ""
            lnk = f"-I {utils_dir} {os.path.join(utils_dir, 'polybench.c')}" if "polybench" in c_path else "-lm"

            if not run_compile(f"clang -O3 {dest_c} {lnk} -o {exe_o3}"): 
                print(f"      ❌ {name}: O3 Compile Failed")
                continue
            
            t_o3s = []
            for _ in range(3):
                s = time.time(); 
                if run_exec(exe_o3): t_o3s.append(time.time()-s)
            if not t_o3s: 
                print(f"      ❌ {name}: O3 Run Failed")
                continue
            t_o3 = statistics.median(t_o3s)
            
            base_ir = os.path.join(WORK_DIR, f"{name}.ll"); opt_ir = os.path.join(WORK_DIR, f"{name}_opt.ll"); exe_ai = os.path.join(WORK_DIR, f"{name}_ai")
            
            if not run_compile(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}"): continue
            if not run_compile(f"opt -passes='{','.join(seq)}' {base_ir} -S -o {opt_ir}"): 
                print(f"      ❌ {name}: Opt Failed (Seq: {seq})")
                continue
            if not run_compile(f"clang {opt_ir} {lnk} -lm -o {exe_ai}"): 
                print(f"      ❌ {name}: AI Link Failed")
                continue
            
            t_ais = []
            for _ in range(3):
                s = time.time(); 
                if run_exec(exe_ai): t_ais.append(time.time()-s)
            if not t_ais: 
                print(f"      ❌ {name}: AI Run Failed")
                continue
            t_ai = statistics.median(t_ais)
            
            spd = t_o3 / t_ai
            print(f"      ✅ {name}: {spd:.4f}x (SeqLen: {len(seq)})")
            speedups.append(spd)
        except Exception as e:
            print(f"      💥 Exception on {name}: {e}")
            pass
        
    model.train()
    if not speedups: return 0.0
    return sum(speedups) / len(speedups)

def reward_weighted_loss(logits, targets, rewards, pad_idx):
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    mask = (targets != pad_idx).float()
    seq_log_prob = (token_log_probs * mask).sum(dim=1)
    return - (rewards * seq_log_prob).mean()

def resolve_path(p):
    if pd.isna(p): return None
    if os.path.exists(p): return p
    rel = p.replace("/app/", "").replace("polybench/", "polybench_full/")
    loc = os.path.join(os.path.join(FYP_ROOT, "compiler_space"), rel)
    return loc if os.path.exists(loc) else None

def load_split_list(filename):
    path = os.path.join(SPLIT_DIR, filename)
    with open(path, 'r') as f:
        return {data_utils.normalize_name(l.strip()) for l in f if l.strip()}

# ================= MAIN =================
def main():
    print("🧪 DRY RUN: LIVE VALIDATION CHECK")
    
    # 1. Load Data
    print("1. Loading Data...")
    df_rl = pd.read_csv(DATA_FILE)
    df_feat = pd.read_csv(FEATURES_FILE)
    df_man = pd.read_csv(MANIFEST_FILE)
    
    df_rl['key'] = df_rl['benchmark_name'].apply(data_utils.normalize_name)
    df_feat['key'] = df_feat['benchmark_name'].apply(data_utils.normalize_name)
    
    df = pd.merge(df_rl, df_feat, on='key', suffixes=('', '_f'))
    df = pd.merge(df, df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')
    df['local_path'] = df['original_path'].apply(resolve_path)
    
    train_keys = load_split_list("train_benchmarks.txt")
    val_keys = load_split_list("val_benchmarks.txt")
    
    df_train = df[df['key'].isin(train_keys)].copy()
    
    # Validation Pool (Must have paths)
    df_val = df[df['key'].isin(val_keys)].copy() 
    val_subset = df_val[df_val['local_path'].notna()].drop_duplicates('benchmark_name')
    
    print(f"   Train: {len(df_train)} | Val Pool: {len(val_subset)}")

    # 2. Setup Model
    print("2. Initializing Model...")
    with open(VOCAB_FILE, 'r') as f: vocab = json.load(f)
    ds = RLDatasetV2(df_train, vocab)
    loader = DataLoader(ds, batch_size=512, shuffle=True)
    
    model = CompilerPolicyV2(vocab_size=len(vocab), hidden_dim=256, dec_layers=4, heads=8, dropout=0.1).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=0.001) # High LR for quick learning test
    
    # 3. Train Loop (5 Epochs)
    print("3. Starting Loop...")
    for epoch in range(1, 6):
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
        print(f"   Ep {epoch}: Loss={avg_loss:.4f}", end="")
        
        # LIVE VAL
        val_score = live_validate(model, vocab, val_subset)
        print(f" | Avg Speedup={val_score:.4f}x")

    if os.path.exists(WORK_DIR): shutil.rmtree(WORK_DIR)
    print("\n✅ DRY RUN COMPLETE.")

if __name__ == "__main__":
    main()