import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import subprocess
import time
import statistics
import pickle
import shutil
import sys
import math
import json
import argparse
from collections import OrderedDict
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Set headless plotting
plt.switch_backend('Agg')

# ================= CONFIGURATION =================
# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)

# Ensure Python can find our modules
if RL_DIR not in sys.path:
    sys.path.append(RL_DIR)

# Import the BEAST Model
try:
    from RL_GAT2T.final_model import CompilerPolicy
except ImportError:
    print("❌ Critical: Could not import 'CompilerPolicy' from 'final_model.py'")
    sys.exit(1)

import data_utils

# Model Artifacts
MODEL_PATH = os.path.join(CURRENT_DIR, "saved_models", "GAT2T_i0_final.pth") # Pointing to the TRAINED final model
ARTIFACTS_PATH = os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl")

# Data
FEATURES_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
TEST_SPLIT_FILE = os.path.join(CURRENT_DIR, "data", "splits", "safe_benchmarks.txt")
MANIFEST_FILE = os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv")

# Outputs
OUTPUT_DIR = os.path.join(CURRENT_DIR, "test_runs", "i0_final")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "results.csv")
METRICS_JSON = os.path.join(OUTPUT_DIR, "summary.json")

# Source Code Root
SOURCE_CODE_ROOT = os.path.join(FYP_ROOT, "compiler_space")

# Temporary Work Directory
WORK_DIR = os.path.expanduser("~/fyp_eval_area")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HELPERS =================
def load_resources():
    if not os.path.exists(ARTIFACTS_PATH):
        print(f"❌ Artifacts not found at {ARTIFACTS_PATH}")
        return None, None
        
    with open(ARTIFACTS_PATH, "rb") as f:
        artifacts = pickle.load(f)
    
    # Cast Scaler to Float32
    artifacts['scaler_mean'] = artifacts['scaler_mean'].astype(np.float32)
    artifacts['scaler_scale'] = artifacts['scaler_scale'].astype(np.float32)

    # Init Model (The Beast Config)
    # Must match train_i0_fixed.py hyperparams: Dim=256, Heads=8, Layers=4
    model = CompilerPolicy(
        input_dim=artifacts['input_dim'], 
        vocab_size=len(artifacts['vocab']), 
        hidden_dim=256, 
        dec_layers=4, 
        heads=8,       # Updated from 4 to 8
        dropout=0.0    # No dropout during inference
    ).to(DEVICE)
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model weights not found at {MODEL_PATH}")
        return None, None

    # Load State (Direct Load - No Adapter needed for same class)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    except RuntimeError as e:
        print(f"❌ State Dict Mismatch! Error: {e}")
        return None, None

    model.eval()
    return model, artifacts

def predict_sequence(model, features, artifacts):
    features = np.nan_to_num(features)
    
    # Dim Check
    target_dim = artifacts['scaler_mean'].shape[0]
    if features.shape[0] < target_dim:
        features = np.pad(features, (0, target_dim - features.shape[0]))
    elif features.shape[0] > target_dim:
        features = features[:target_dim]

    norm = (features - artifacts['scaler_mean']) / artifacts['scaler_scale']
    norm = norm.astype(np.float32)
    
    t_in = torch.tensor(norm).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        # The Beast Model handles projection internally
        # We assume the model class has a 'forward' that calls generate or we call generate directly
        # CompilerPolicy has a generate() method taking (memory, batch_size)
        
        # We need to project features first because generate() expects 'memory'
        # CompilerPolicy.feature_proj exists
        memory = model.feature_proj(t_in).unsqueeze(1) 
        
        out = model.generate(memory, batch_size=1)
        
        if out.dim() == 3: out = out.argmax(dim=-1)
        token_ids = out.squeeze().cpu().numpy()

    if token_ids.ndim == 0: token_ids = np.array([token_ids])
    
    vocab = artifacts["vocab"]
    inv_vocab = {v: k for k, v in vocab.items()}
    
    seq = []
    for tid in token_ids:
        word = inv_vocab.get(tid.item(), "")
        if word in ["<SOS>", "<PAD>"]: continue
        if word == "<EOS>": break
        seq.append(word.lstrip('-'))
            
    return seq

def remap_path(cloud_path):
    if pd.isna(cloud_path): return None
    rel_path = cloud_path.replace("/app/", "")
    if rel_path.startswith("polybench/"):
        rel_path = rel_path.replace("polybench/", "polybench_full/")
    return os.path.join(SOURCE_CODE_ROOT, rel_path)

# ================= EXECUTION ENGINE =================
def setup_work_dir(c_file, is_poly):
    if os.path.exists(WORK_DIR): shutil.rmtree(WORK_DIR)
    os.makedirs(WORK_DIR)
    
    filename = os.path.basename(c_file)
    safe_c = os.path.join(WORK_DIR, filename)
    shutil.copy(c_file, safe_c)
    
    utils = None
    if is_poly:
        orig_utils = os.path.join(SOURCE_CODE_ROOT, "polybench_full", "utilities")
        utils = os.path.join(WORK_DIR, "utilities")
        shutil.copytree(orig_utils, utils)
    return safe_c, utils

def run_command(cmd, timeout=3.0):
    try:
        subprocess.run(cmd, shell=True, check=True, 
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, 
                       input=b"0\n"*1000, timeout=timeout)
        return True
    except: return False

def compile_and_run_ai(c_file, passes, utils_dir):
    if not passes: return None
    bench = os.path.basename(c_file).replace(".c", "")
    base_ir = os.path.join(WORK_DIR, f"{bench}.ll")
    opt_ir = os.path.join(WORK_DIR, f"{bench}_opt.ll")
    exe = os.path.join(WORK_DIR, f"{bench}.exe")
    
    include = f"-I {WORK_DIR}"
    link = ""
    if utils_dir:
        include += f" -I {utils_dir} -DPOLYBENCH_TIME"
        link = os.path.join(utils_dir, "polybench.c")

    if not run_command(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {include} {c_file} -o {base_ir}"): return None
    
    p_str = ",".join(passes)
    if not run_command(f"opt -passes='{p_str}' {base_ir} -S -o {opt_ir}"): return None
    
    if not run_command(f"clang {opt_ir} {link} -lm -o {exe}"): return None
    
    times = []
    for _ in range(3):
        s = time.time()
        if not run_command(exe): return None
        times.append(time.time() - s)
    return statistics.median(times)

def measure_o3(c_file, utils_dir):
    bench = os.path.basename(c_file).replace(".c", "")
    exe = os.path.join(WORK_DIR, f"{bench}_o3.exe")
    
    include = f"-I {WORK_DIR}"
    link = ""
    if utils_dir:
        include += f" -I {utils_dir} -DPOLYBENCH_TIME"
        link = os.path.join(utils_dir, "polybench.c")

    if not run_command(f"clang -O3 {include} {c_file} {link} -lm -o {exe}"): return None
    
    times = []
    for _ in range(3):
        s = time.time()
        if not run_command(exe): return None
        times.append(time.time() - s)
    return statistics.median(times)

def save_analysis(df, output_dir):
    if len(df) == 0: return

    # 1. Plot Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['speedup'], kde=True, bins=20)
    plt.axvline(1.0, color='r', linestyle='--', label='Baseline (-O3)')
    plt.title("Speedup Distribution")
    plt.xlabel("Speedup (Higher is Better)")
    plt.legend()
    plt.savefig(os.path.join(output_dir, "dist_plot.png"))
    plt.close()

    # 2. Top Wins
    top_k = df.nlargest(15, 'speedup')
    plt.figure(figsize=(12, 8))
    sns.barplot(data=top_k, y='benchmark', x='speedup', hue='benchmark', palette='viridis', legend=False)
    plt.axvline(1.0, color='r', linestyle='--')
    plt.title("Top 15 Optimization Wins")
    plt.savefig(os.path.join(output_dir, "top_wins.png"))
    plt.close()

    # 3. JSON Summary
    valid_speedups = df['speedup'][df['speedup'] > 0]
    geomean = np.exp(np.log(valid_speedups).mean()) if len(valid_speedups) > 0 else 0.0
    
    stats = {
        "total_valid_comparisons": len(df),
        "geometric_mean_speedup": round(geomean, 4),
        "average_speedup": round(df['speedup'].mean(), 4),
        "max_speedup": round(df['speedup'].max(), 4),
        "min_speedup": round(df['speedup'].min(), 4),
        "win_rate_percent": round((df['speedup'] > 1.0).mean() * 100, 2),
        "best_benchmark": df.loc[df['speedup'].idxmax(), 'benchmark'],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(METRICS_JSON, "w") as f:
        json.dump(stats, f, indent=4)

    print(f"\n📊 Stats saved to {METRICS_JSON}")

# ================= MAIN =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    print(f"--- 🚀 EVALUATING i0 (FINAL MODEL) ---")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Load Model
    model, artifacts = load_resources()
    if not model: return
    
    # 2. Data Loading
    print("Loading Features & Splits...")
    
    with open(TEST_SPLIT_FILE, 'r') as f:
        test_names = {l.strip() for l in f if l.strip()}
        
    df = pd.read_csv(FEATURES_FILE)
    df['key'] = df['benchmark_name'].apply(lambda x: str(x).strip())
    
    # Merge Manifest
    if os.path.exists(MANIFEST_FILE):
        manifest = pd.read_csv(MANIFEST_FILE)
        manifest['benchmark_name'] = manifest['benchmark_name'].apply(lambda x: str(x).strip())
        df = df.merge(manifest[['benchmark_name', 'original_path']], on='benchmark_name', how='left')
    
    # Resolve Path
    def _resolve_local_path(row):
        op = row.get('original_path')
        sp = row.get('source_path')
        if pd.notna(op) and os.path.exists(str(op)): return str(op)
        if pd.notna(sp):
            rp = remap_path(str(sp))
            if rp and os.path.exists(rp): return rp
        return None

    df['local_path'] = df.apply(_resolve_local_path, axis=1)

    # Filter Valid
    valid_df = df[
        df['key'].isin(test_names) & 
        df['local_path'].notna()
    ].copy()
    
    valid_df = valid_df.drop_duplicates(subset=['key'])
    
    print(f"Total Test Benchmarks found locally: {len(valid_df)}")
    
    feat_cols = [c for c in valid_df.columns if c not in ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']]

    if args.limit:
        valid_df = valid_df.iloc[:args.limit]
        print(f"⚠️ LIMITING TO {args.limit}")

    # 3. Execution Loop
    results = []
    
    # Progress Bar Setup
    pbar = tqdm(valid_df.iterrows(), total=len(valid_df), unit="bench")
    ok_count = 0
    total_speedup = 0.0
    
    for _, row in pbar:
        name = row['benchmark_name']
        c_path = row['local_path']
        is_poly = "polybench" in c_path
        
        # Setup
        try:
            safe_c, safe_utils = setup_work_dir(c_path, is_poly)
        except: continue
        
        # Predict
        feats = row[feat_cols].values
        feats = pd.to_numeric(feats, errors='coerce')
        seq = predict_sequence(model, feats, artifacts)
        
        # Measure
        t_o3 = measure_o3(safe_c, safe_utils)
        
        # IGNORE O3 FAILS
        if not t_o3: continue
            
        t_ai = compile_and_run_ai(safe_c, seq, safe_utils)
        
        # IGNORE AI FAILS
        if not t_ai: continue

        # Success!
        speedup = t_o3 / t_ai
        ok_count += 1
        total_speedup += speedup
        current_avg = total_speedup / ok_count
        
        pbar.set_postfix({'OK': ok_count, 'AvgSPD': f"{current_avg:.2f}x"})
        
        results.append({
            "benchmark": name,
            "o3_time": t_o3,
            "ai_time": t_ai,
            "speedup": speedup,
            "sequence": ",".join(seq)
        })

    # 4. Final Save & Analysis
    if results:
        res_df = pd.DataFrame(results)
        res_df.to_csv(OUTPUT_CSV, index=False)
        print("\n" + "="*50)
        print(f"Saved to: {OUTPUT_CSV}")
        save_analysis(res_df, OUTPUT_DIR)
        print("="*50)
    else:
        print("\n⚠️ No successful comparisons found.")

if __name__ == "__main__":
    main()
