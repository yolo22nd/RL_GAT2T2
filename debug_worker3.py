import os
import shutil
import sys
import pandas as pd
import numpy as np
import torch
import subprocess
import pickle

# ================= SETUP =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T.final_model import ConditionalCompilerPolicy
from RL_GAT2T.worker_2_train import SpeedupRegressor
import data_utils

WORK_DIR = os.path.expanduser("~/debug_w3_area")
MANIFEST_FILE = os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv")
FEATURES_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")
DEVICE = torch.device("cpu") # Debug on CPU

def log(msg):
    print(f"[DEBUG] {msg}")

def test_setup_work_dir(c_file, name, poly_utils):
    log(f"   Attempting Setup for: {name}")
    log(f"   Source: {c_file}")
    log(f"   Work Dir: {WORK_DIR}")
    
    try:
        # 1. Clean/Create Work Dir
        if os.path.exists(WORK_DIR):
            log("   Cleaning existing work dir...")
            shutil.rmtree(WORK_DIR)
        os.makedirs(WORK_DIR, exist_ok=True)
        log("   Work dir created.")
        
        # 2. Copy C File
        dest_c = os.path.join(WORK_DIR, f"{name}.c")
        shutil.copy(c_file, dest_c)
        log(f"   Copied C file to: {dest_c}")
        
        # 3. Polybench
        utils_dir = None
        if "polybench" in c_file:
            log(f"   Polybench detected. Utils source: {poly_utils}")
            if os.path.exists(poly_utils):
                utils_dir = os.path.join(WORK_DIR, "utilities")
                shutil.copytree(poly_utils, utils_dir)
                log(f"   Copied Utils to: {utils_dir}")
            else:
                log("   ⚠️ Polybench Utils SOURCE missing!")
        
        return dest_c, utils_dir
        
    except Exception as e:
        log(f"❌ SETUP CRASH: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def main():
    log("🚀 STARTING FORENSIC DEBUG")
    
    # 1. Load Data Frame
    log("Loading Dataframe...")
    df_feat = pd.read_csv(FEATURES_FILE)
    df_man = pd.read_csv(MANIFEST_FILE)
    df = df_feat.merge(df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')
    
    # 2. Pick a target
    # We pick 'algo_c_binary_search_179' because we know it works
    target = df[df['benchmark_name'] == 'algo_c_binary_search_179']
    if target.empty:
        log("Target not found, picking first row.")
        target = df.iloc[[0]]
        
    row = target.iloc[0]
    name = row['benchmark_name']
    
    # 3. Path Resolution Logic (Replicated exactly)
    p = row['original_path']
    c_path = None
    if pd.isna(p): 
        log("Path is NaN")
    elif os.path.exists(p): 
        c_path = p
        log(f"Found Absolute Path: {c_path}")
    else:
        rel = p.replace("/app/", "").replace("polybench/", "polybench_full/")
        loc = os.path.join(os.path.join(FYP_ROOT, "compiler_space"), rel)
        if os.path.exists(loc):
            c_path = loc
            log(f"Resolved Relative Path: {c_path}")
        else:
            log(f"❌ Resolution Failed. Tried: {loc}")
            return

    # 4. Test Setup
    poly_utils = os.path.join(FYP_ROOT, "compiler_space/polybench_full/utilities")
    safe_c, utils = test_setup_work_dir(c_path, name, poly_utils)
    
    if not safe_c:
        log("❌ Test Aborted at Setup.")
        return
        
    log("✅ Setup Success.")

if __name__ == "__main__":
    main()
