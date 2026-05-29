import sys
import torch
import pandas as pd
import numpy as np
import os
import shutil
import json
import pickle
import argparse
from tqdm import tqdm

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T.final_model import ConditionalCompilerPolicy
from RL_GAT2T.worker_2_train import SpeedupRegressor
import data_utils

# Paths
ARTIFACTS_PATH = os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl")
FEATURES_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
TRAIN_SPLIT = os.path.join(CURRENT_DIR, "data", "splits", "train_benchmarks.txt")
IR_DATASET_DIR = os.path.join(FYP_ROOT, "IR_Dataset")

DOCKER_CTX = os.path.join(FYP_ROOT, "dataset_14k_prep", "docker_context")
TARGET_IR_DIR = os.path.join(DOCKER_CTX, "ir_files")
SEED_FILE = os.path.join(DOCKER_CTX, "seed_sequences.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HELPERS =================
def load_models(iter_tag):
    if not os.path.exists(ARTIFACTS_PATH):
        print("❌ Artifacts missing."); sys.exit(1)
        
    with open(ARTIFACTS_PATH, "rb") as f:
        artifacts = pickle.load(f)
    
    artifacts['scaler_mean'] = artifacts['scaler_mean'].astype(np.float32)
    artifacts['scaler_scale'] = artifacts['scaler_scale'].astype(np.float32)

    # 1. Load Policy (Best)
    policy_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_best.pth")
    if not os.path.exists(policy_path):
        print(f"❌ Policy not found: {policy_path}"); sys.exit(1)
        
    policy = ConditionalCompilerPolicy(
        input_dim=artifacts['input_dim'], vocab_size=len(artifacts['vocab']),
        hidden_dim=256, dec_layers=4, heads=8, dropout=0.0
    ).to(DEVICE)
    policy.load_state_dict(torch.load(policy_path, map_location=DEVICE))
    policy.eval()
    
    # 2. Load Regressor
    reg_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_regressor.pth")
    regressor = SpeedupRegressor(artifacts['input_dim']).to(DEVICE)
    if os.path.exists(reg_path):
        regressor.load_state_dict(torch.load(reg_path, map_location=DEVICE))
        regressor.eval()
        print(f"   Loaded Regressor: {os.path.basename(reg_path)}")
    else:
        print("⚠️ Regressor not found. Using static 1.5x prompt.")
        regressor = None
        
    return policy, regressor, artifacts

def generate_seeds(policy, regressor, artifacts):
    print("🧠 GENERATING SEEDS (Dynamic Prompting)...")
    
    with open(TRAIN_SPLIT, 'r') as f:
        train_keys = {l.strip() for l in f if l.strip()}
    
    df = pd.read_csv(FEATURES_FILE)
    df['key'] = df['benchmark_name'].apply(lambda x: str(x).strip())
    df_train = df[df['key'].isin(train_keys)].copy()
    
    vocab = artifacts['vocab']
    inv_vocab = {v: k for k, v in vocab.items()}
    feat_cols = [c for c in df.columns if c not in ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']]
    
    seeds = {}
    
    for _, row in tqdm(df_train.iterrows(), total=len(df_train), unit="seq"):
        name = row['benchmark_name']
        feats = pd.to_numeric(row[feat_cols].values, errors='coerce')
        feats = np.nan_to_num(feats)
        
        # Norm
        norm = (feats - artifacts['scaler_mean']) / artifacts['scaler_scale']
        t_in = torch.tensor(norm.astype(np.float32)).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            # Determine Target Speedup
            if regressor:
                pred_log = regressor(t_in).item()
                pred_speedup = np.exp(pred_log)
                # Be optimistic (1.2x of predicted) but cap at 5.0
                target_val = min(5.0, max(1.05, pred_speedup * 1.2))
            else:
                target_val = 1.5
            
            t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
            
            # Predict Sequence
            state_emb = policy.feature_proj(t_in).unsqueeze(1)
            reward_emb = policy.reward_proj(t_tgt).unsqueeze(1)
            memory = torch.cat([state_emb, reward_emb], dim=1)
            out = policy.generate(memory, 1)
            
            if out.dim() == 3: out = out.argmax(dim=-1)
            token_ids = out.squeeze().cpu().numpy()
            
        if token_ids.ndim == 0: token_ids = np.array([token_ids])
        
        seq_list = []
        for tid in token_ids:
            word = inv_vocab.get(tid.item(), "")
            if word in ["<SOS>", "<PAD>"]: continue
            if word == "<EOS>": break
            seq_list.append(word.lstrip('-'))
            
        seeds[name] = seq_list
        
    return seeds

def stage_files(seed_keys):
    print("📦 STAGING IR FILES...")
    if os.path.exists(TARGET_IR_DIR): shutil.rmtree(TARGET_IR_DIR)
    os.makedirs(TARGET_IR_DIR)
    
    count = 0
    # Pre-index source
    source_map = {f.replace(".ll", ""): f for f in os.listdir(IR_DATASET_DIR) if f.endswith(".ll")}
    
    for key in tqdm(seed_keys, unit="file"):
        fname = source_map.get(key)
        # Fuzzy match fallback
        if not fname:
            for k in source_map:
                if key in k: fname = source_map[k]; break
        
        if fname:
            shutil.copy2(os.path.join(IR_DATASET_DIR, fname), os.path.join(TARGET_IR_DIR, f"{key}.ll"))
            count += 1
            
    print(f"   ✅ Staged {count} files.")

def sort_seeds_by_runtime(seeds):
    print("⏳ Optimizing Schedule (LPT Sort)...")
    
    # Load history to find runtimes
    history_file = os.path.join(CURRENT_DIR, "data", "rl_data_cumulative_i2.csv") # Or latest
    
    runtime_map = {}
    if os.path.exists(history_file):
        try:
            df = pd.read_csv(history_file)
            # Average runtime per benchmark
            # (If runtime col missing, use proxy like len(sequence) or file size, but runtime is best)
            if 'runtime' in df.columns:
                runtime_map = df.groupby('benchmark_name')['runtime'].mean().to_dict()
        except: pass
        
    # Sort: Descending Runtime (Heavy first), then Name
    # Default runtime = 0 if unknown
    sorted_keys = sorted(seeds.keys(), key=lambda k: runtime_map.get(k, 0), reverse=True)
    
    # Reconstruct dict
    sorted_seeds = {k: seeds[k] for k in sorted_keys}
    return sorted_seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True, help="Current Iteration Tag (e.g., i2)")
    args = parser.parse_args()
    
    print(f"🌱 WORKER 4: SEED & STAGE ({args.iter})")
    
    # 1. Models
    policy, reg, art = load_models(args.iter)
    
    # 2. Seeds
    seeds = generate_seeds(policy, reg, art)
    
    with open(SEED_FILE, 'w') as f:
        json.dump(seeds, f)
    print(f"   Saved {len(seeds)} seeds to {SEED_FILE}")
    
    # 3. Stage
    stage_files(set(seeds.keys()))
    
    print("✅ Worker 4 Complete.")

if __name__ == "__main__":
    main()
