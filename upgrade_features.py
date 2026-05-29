import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import RobustScaler

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)

# Inputs
MANIFEST_FILE = os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv")
BIG_FEATURES_FILE = os.path.join(FYP_ROOT, "GAT_ls_dataset", "GAT_ls_dataset_fused.csv")

# Output
TARGET_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")

# Feature Groups
STATIC_COLS = [
    'max_loop_depth', 'total_loops', 'scev_predictable_count', 
    'cfg_num_blocks', 'cfg_dom_tree_depth', 'static_total_insts',
    'static_alloca', 'static_load', 'static_store', 'static_gep', 
    'static_branch', 'static_phi', 'static_call', 'static_fadd', 
    'static_fmul', 'static_icmp'
]

def normalize_name(name_str):
    if pd.isna(name_str): return ""
    return str(name_str).strip()

def main():
    print("🚀 UPGRADING FEATURE DATASET (116 -> 402 Dims)")
    print("-" * 50)
    
    # 1. Load Manifest (The 9,529 Survivors)
    if not os.path.exists(MANIFEST_FILE):
        print(f"❌ Manifest missing: {MANIFEST_FILE}")
        return
    df_man = pd.read_csv(MANIFEST_FILE)
    df_man['key'] = df_man['benchmark_name'].apply(normalize_name)
    print(f"   Manifest Rows: {len(df_man)}")

    # 2. Load Big Features
    if not os.path.exists(BIG_FEATURES_FILE):
        print(f"❌ Big Features missing: {BIG_FEATURES_FILE}")
        return
    df_big = pd.read_csv(BIG_FEATURES_FILE)
    df_big['key'] = df_big['benchmark_name'].apply(normalize_name)
    print(f"   Big Feature Rows: {len(df_big)}")
    print(f"   Original Cols: {len(df_big.columns)}")

    # 3. Merge (Inner Join)
    # This keeps only rows present in the clean manifest
    df_final = pd.merge(df_man[['benchmark_name', 'key']], df_big, on='key', how='inner', suffixes=('', '_drop'))
    
    # Cleanup
    df_final = df_final.loc[:, ~df_final.columns.str.endswith('_drop')]
    df_final = df_final.drop(columns=['key'])
    
    print(f"   Merged Rows: {len(df_final)}")
    
    # 4. Feature Engineering
    print("\n🔬 Applying Feature Engineering...")
    
    # Identify Columns
    gnn_cols = [c for c in df_final.columns if c.startswith('gnn_')]
    embed_cols = [c for c in df_final.columns if c.startswith('embed_')]
    
    print(f"   GNN Cols: {len(gnn_cols)}")
    print(f"   Embed Cols: {len(embed_cols)}")
    print(f"   Static Cols: {len(STATIC_COLS)}")
    
    # Validate
    expected_dim = len(gnn_cols) + len(embed_cols) + len(STATIC_COLS)
    print(f"   Total Feature Dim: {expected_dim}")
    
    if len(gnn_cols) == 0:
        print("❌ CRITICAL: GNN columns missing! Check source CSV.")
        return

    # Scale Static Features (RobustScaler handles outliers like 50,000 instructions)
    print("   Scaling Static Features (RobustScaler)...")
    scaler = RobustScaler()
    
    # Handle NaNs in static cols before scaling
    df_final[STATIC_COLS] = df_final[STATIC_COLS].fillna(0)
    
    # Fit & Transform
    scaled_static = scaler.fit_transform(df_final[STATIC_COLS])
    
    # Replace in DataFrame
    df_final[STATIC_COLS] = scaled_static
    
    # 5. Save
    df_final.to_csv(TARGET_FILE, index=False)
    print("-" * 50)
    print(f"✅ UPGRADE COMPLETE.")
    print(f"   Saved to: {TARGET_FILE}")
    print(f"   Dimensions: {df_final.shape}")

if __name__ == "__main__":
    main()