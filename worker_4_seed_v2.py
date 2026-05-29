import torch
import pandas as pd
import numpy as np
import os
import shutil
import json
import pickle
import argparse
import xgboost as xgb
import sys
from tqdm import tqdm

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T.final_model_v2 import CompilerPolicyV2
import data_utils

# Paths
FEATURES_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
TRAIN_SPLIT = os.path.join(CURRENT_DIR, "data", "splits", "train_benchmarks.txt")
IR_DATASET_DIR = os.path.join(FYP_ROOT, "IR_Dataset")

DOCKER_CTX = os.path.join(FYP_ROOT, "dataset_14k_prep", "docker_context")
TARGET_IR_DIR = os.path.join(DOCKER_CTX, "ir_files")
SEED_FILE = os.path.join(DOCKER_CTX, "seed_sequences.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HELPERS =================
def load_models(iter_tag):
    # 1. XGBoost
    xgb_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_xgb.json")
    regressor = None
    if os.path.exists(xgb_path):
        regressor = xgb.Booster()
        regressor.load_model(xgb_path)
    else:
        print(f"⚠️ Regressor missing: {xgb_path}")

    # 2. Policy V2 (Load the BEST model, usually saved by evaluator)
    model_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_best.pth")
    if not os.path.exists(model_path):
        # Fallback to Short if Best not explicit
        model_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_100.pth")
        
    if not os.path.exists(model_path):
        print(f"❌ Policy not found: {model_path}"); sys.exit(1)
        
    print(f"   Loading Policy: {os.path.basename(model_path)}")
        
    vocab_file = os.path.join(CURRENT_DIR, "data", "vocab.json")
    with open(vocab_file, 'r') as f: vocab = json.load(f)
    
    # Check artifacts for scaler only
    with open(os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl"), "rb") as f:
        artifacts = pickle.load(f)
        artifacts['scaler_mean'] = artifacts['scaler_mean'].astype(np.float32)
        artifacts['scaler_scale'] = artifacts['scaler_scale'].astype(np.float32)
    
    # NOTE: Ensure dec_layers matches training. We switched to 4 layers for success.
    # If the file was trained with 6, this will crash. Assuming 4 based on your success report.
    try:
        model = CompilerPolicyV2(vocab_size=len(vocab), hidden_dim=256, dec_layers=4, heads=8, dropout=0.0).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    except RuntimeError:
        print("   ⚠️ Shape mismatch (Layer Count?). Trying 6 layers...")
        model = CompilerPolicyV2(vocab_size=len(vocab), hidden_dim=256, dec_layers=6, heads=8, dropout=0.0).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    model.eval()
    return model, regressor, artifacts, vocab

def generate_seeds(policy, regressor, artifacts, vocab):
    print("🧠 GENERATING SEEDS (XGBoost + Policy V2)...")
    
    with open(TRAIN_SPLIT, 'r') as f: train_keys = {l.strip() for l in f if l.strip()}
    
    df = pd.read_csv(FEATURES_FILE)
    df['key'] = df['benchmark_name'].apply(data_utils.normalize_name)
    df_train = df[df['key'].isin(train_keys)].copy()
    
    inv_vocab = {v: k for k, v in vocab.items()}
    feat_cols = [c for c in df.columns if c not in ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']]
    
    seeds = {}
    
    for _, row in tqdm(df_train.iterrows(), total=len(df_train), unit="seq"):
        name = row['benchmark_name']
        
        # Prepare Features
        raw_feats = pd.to_numeric(row[feat_cols].values, errors='coerce')
        raw_feats = np.nan_to_num(raw_feats).astype(np.float32)
        norm_feats = (raw_feats - artifacts['scaler_mean']) / artifacts['scaler_scale']
        
        # Determine Target Speedup
        if regressor:
            dmat = xgb.DMatrix(raw_feats.reshape(1, -1))
            pred_log = regressor.predict(dmat)[0]
            pred_speedup = np.exp(pred_log)
            # INCREASED OPTIMISM TO 1.3x
            target_val = min(5.0, max(1.05, pred_speedup * 1.3)) 
        else:
            target_val = 1.5
            
        # Predict Sequence
        gnn = torch.tensor(row.filter(like='gnn_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
        sem = torch.tensor(row.filter(like='embed_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
        exclude = list(row.filter(like='gnn_').index) + list(row.filter(like='embed_').index) + \
                  ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']
        stat = torch.tensor(row.drop(exclude, errors='ignore').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
        t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
        
        with torch.no_grad():
            out = policy(gnn, sem, stat, t_tgt)
            if out.dim() == 3: out = out.argmax(dim=-1)
            token_ids = out.squeeze().cpu().numpy()
            
        if token_ids.ndim == 0: token_ids = np.array([token_ids])
        
        seq_list = []
        for tid in token_ids:
            word = inv_vocab.get(tid.item(), "")
            if word in ["<SOS>", "<PAD>", "<EOS>"]: continue
            seq_list.append(word.lstrip('-'))
            
        seeds[name] = seq_list
        
    return seeds

def stage_files(seed_keys):
    print("📦 STAGING IR FILES...")
    if os.path.exists(TARGET_IR_DIR): shutil.rmtree(TARGET_IR_DIR)
    os.makedirs(TARGET_IR_DIR)
    
    count = 0
    source_map = {f.replace(".ll", ""): f for f in os.listdir(IR_DATASET_DIR) if f.endswith(".ll")}
    
    for key in tqdm(seed_keys, unit="file"):
        fname = source_map.get(key)
        if not fname:
            for k in source_map:
                if key in k: fname = source_map[k]; break
        
        if fname:
            shutil.copy2(os.path.join(IR_DATASET_DIR, fname), os.path.join(TARGET_IR_DIR, f"{key}.ll"))
            count += 1
            
    print(f"   ✅ Staged {count} files.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True)
    args = parser.parse_args()
    
    print(f"🌱 WORKER 4 V2: SEED & STAGE ({args.iter})")
    
    # 1. Models
    policy, reg, art, vocab = load_models(args.iter)
    
    # 2. Seeds
    seeds = generate_seeds(policy, reg, art, vocab)
    
    with open(SEED_FILE, 'w') as f:
        json.dump(seeds, f)
    print(f"   Saved {len(seeds)} seeds to {SEED_FILE}")
    
    # 3. Stage
    stage_files(set(seeds.keys()))
    
    print("✅ Worker 4 Complete.")

if __name__ == "__main__":
    main()