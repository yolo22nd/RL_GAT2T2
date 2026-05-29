import torch
import pandas as pd
import numpy as np
import os
import shutil
import sys
import subprocess
import pickle
import time

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T.final_model_v2 import CompilerPolicyV2
import data_utils

# Data Paths
FEATURES_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
MANIFEST_FILE = os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv")
VAL_SPLIT_FILE = os.path.join(CURRENT_DIR, "data", "splits", "val_benchmarks.txt")
ARTIFACTS_PATH = os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl")

WORK_DIR = os.path.expanduser("~/debug_v2_full")
DEVICE = torch.device("cpu")

def log(msg):
    print(f"[DEBUG] {msg}")

def run_cmd(cmd):
    try:
        # Use timeout to catch hangs
        res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, input=b"0\n"*1000, timeout=10.0)
        return res.returncode == 0, res.stderr.decode().strip()[:200]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)

def resolve_path(p):
    if pd.isna(p): return None
    if os.path.exists(p): return p
    rel = p.replace("/app/", "").replace("polybench/", "polybench_full/")
    loc = os.path.join(os.path.join(FYP_ROOT, "compiler_space"), rel)
    return loc if os.path.exists(loc) else None

def main():
    log("🚀 STARTING V2 FULL SYSTEM CHECK")
    
    # 1. LOAD DATA & PATHS
    log("1. Loading Data...")
    df_feat = pd.read_csv(FEATURES_FILE)
    df_man = pd.read_csv(MANIFEST_FILE)
    
    with open(VAL_SPLIT_FILE, 'r') as f:
        val_keys = {l.strip() for l in f if l.strip()}
    
    df = pd.merge(df_feat, df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')
    df['local_path'] = df['original_path'].apply(resolve_path)
    
    df_val = df[df['benchmark_name'].isin(val_keys)].copy()
    log(f"   Validation Samples: {len(df_val)}")
    
    valid_paths = df_val['local_path'].notna().sum()
    log(f"   Valid Paths: {valid_paths}/{len(df_val)}")
    
    if valid_paths == 0:
        log("❌ CRITICAL: No validation files found on disk!")
        return

    # 2. LOAD ARTIFACTS
    log("2. Loading Artifacts...")
    with open(ARTIFACTS_PATH, "rb") as f:
        artifacts = pickle.load(f)
    
    vocab = artifacts['vocab']
    inv_vocab = {v: k for k, v in vocab.items()}
    scaler_mean = artifacts['scaler_mean'].astype(np.float32)
    scaler_scale = artifacts['scaler_scale'].astype(np.float32)
    
    # Validate feature count
    feat_cols = [c for c in df.columns if c not in ['benchmark_name', 'key', 'local_path', 'original_path']]
    log(f"   Feature Cols in CSV: {len(feat_cols)}")
    log(f"   Scaler Expected: {scaler_mean.shape[0]}")
    
    # 3. TEST MODEL FORWARD PASS
    log("3. Testing Model Forward Pass...")
    model = CompilerPolicyV2(vocab_size=len(vocab), hidden_dim=256, dec_layers=6, heads=8, dropout=0.0).to(DEVICE)
    model.eval()
    
    # Pick one sample
    row = df_val.iloc[0]
    log(f"   Testing on: {row['benchmark_name']}")
    
    try:
        # Prepare inputs exactly like worker_2
        gnn = torch.tensor(row.filter(like='gnn_').values.astype(np.float32)).unsqueeze(0)
        sem = torch.tensor(row.filter(like='embed_').values.astype(np.float32)).unsqueeze(0)
        
        exclude = ['benchmark_name', 'key', 'local_path', 'original_path'] + list(row.filter(like='gnn_').index) + list(row.filter(like='embed_').index)
        stat = torch.tensor(row.drop(exclude).values.astype(np.float32)).unsqueeze(0)
        target = torch.tensor([[1.5]], dtype=torch.float32)
        
        log(f"   Input Shapes: GNN={gnn.shape}, Sem={sem.shape}, Stat={stat.shape}")
        
        with torch.no_grad():
            out = model(gnn, sem, stat, target)
            if out.dim() == 3: out = out.argmax(dim=-1)
            token_ids = out.squeeze().numpy()
            
        seq = []
        for tid in token_ids:
            w = inv_vocab.get(tid.item(), "")
            if w in ["<SOS>", "<PAD>", "<EOS>"]: continue
            seq.append(w.lstrip('-'))
            
        log(f"   Predicted Sequence: {seq}")
        
    except Exception as e:
        log(f"❌ Model Crash: {e}")
        import traceback
        traceback.print_exc()
        return

    # 4. TEST COMPILATION (O3 CHECK)
    log("4. Testing Compilation (Batch of 10)...")
    if os.path.exists(WORK_DIR): shutil.rmtree(WORK_DIR)
    os.makedirs(WORK_DIR)
    
    utils_dir = os.path.join(WORK_DIR, "utilities")
    poly_utils = os.path.join(FYP_ROOT, "compiler_space/polybench_full/utilities")
    if os.path.exists(poly_utils): shutil.copytree(poly_utils, utils_dir)
    
    success_o3 = 0
    test_batch = df_val[df_val['local_path'].notna()].head(10)
    
    for _, row in test_batch.iterrows():
        name = row['benchmark_name']
        c_path = row['local_path']
        dest_c = os.path.join(WORK_DIR, f"{name}.c")
        shutil.copy(c_path, dest_c)
        
        exe_o3 = os.path.join(WORK_DIR, f"{name}_o3")
        
        # Exact command from worker_2
        inc = f"-I {utils_dir} -DPOLYBENCH_TIME" if "polybench" in c_path else ""
        lnk = f"-I {utils_dir} {os.path.join(utils_dir, 'polybench.c')}" if "polybench" in c_path else "-lm"
        
        cmd = f"clang -O3 {dest_c} {lnk} -o {exe_o3}"
        ok, err = run_cmd(cmd)
        
        if ok:
            # Try Running
            ok_run, err_run = run_cmd(exe_o3)
            if ok_run:
                success_o3 += 1
                # log(f"   ✅ {name}")
            else:
                log(f"   ⚠️ {name}: Compile OK, Run Fail ({err_run})")
        else:
            log(f"   ❌ {name}: Compile Fail ({err})")
            
    log(f"   O3 Success Rate: {success_o3}/10")
    
    if success_o3 == 0:
        log("❌ ALL O3 FAILED. Check Clang/Paths.")
    elif success_o3 < 10:
        log("⚠️ Mixed results. Some files might be broken.")
    else:
        log("✅ COMPILATION SYSTEM HEALTHY.")

if __name__ == "__main__":
    main()
